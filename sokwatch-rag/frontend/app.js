/* ═══════════════════════════════════════════════════════════
   SokWatch RAG — Frontend Application
   API calls, message rendering, entity highlighting
   ═══════════════════════════════════════════════════════════ */

(() => {
    "use strict";

    // ── Constants ──────────────────────────────────────────
    const API_BASE = window.location.origin;
    const HISTORY_KEY = "sokwatch_query_history";
    const MAX_HISTORY = 20;

    // Entity regex patterns (mirrors backend entity_extractor.py)
    const ENTITY_PATTERNS = [
        { type: "cve", regex: /\bCVE-\d{4}-\d{4,7}\b/gi },
        { type: "ip", regex: /\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b/g },
        { type: "hash", regex: /\b[0-9a-fA-F]{32}\b/g },
        { type: "domain", regex: /\b(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.){2,}[a-zA-Z]{2,}\b/g },
    ];

    // ── DOM refs ───────────────────────────────────────────
    const $ = (sel) => document.querySelector(sel);
    const $$ = (sel) => document.querySelectorAll(sel);

    const chatContainer = $("#chatContainer");
    const chatEmpty = $("#chatEmpty");
    const queryForm = $("#queryForm");
    const queryInput = $("#queryInput");
    const sendBtn = $("#sendBtn");
    const orgIdInput = $("#orgId");
    const projectIdInput = $("#projectId");
    const intentSelector = $("#intentSelector");
    const sourceToggles = $("#sourceToggles");
    const historyList = $("#historyList");
    const historyClear = $("#historyClear");
    const statusDot = $("#statusDot");
    const statusText = $("#statusText");
    const menuToggle = $("#menuToggle");
    const sidebar = $("#sidebar");

    // Ingestion DOM refs
    const ingestBtn = $("#ingestBtn");
    const ingestStatus = $("#ingestStatus");
    const progressOverlay = $("#progressOverlay");
    const progressCounter = $("#progressCounter");
    const progressBarFill = $("#progressBarFill");
    const progressFile = $("#progressFile");
    const progressDetails = $("#progressDetails");
    const progressLog = $("#progressLog");

    // ── State ──────────────────────────────────────────────
    let currentIntent = "auto";
    let isLoading = false;
    let isIngesting = false;

    // ── Init ───────────────────────────────────────────────
    function init() {
        // Load saved settings
        orgIdInput.value = localStorage.getItem("sokwatch_org_id") || "";
        projectIdInput.value = localStorage.getItem("sokwatch_project_id") || "";

        // Save on change
        orgIdInput.addEventListener("input", () => {
            localStorage.setItem("sokwatch_org_id", orgIdInput.value);
        });
        projectIdInput.addEventListener("input", () => {
            localStorage.setItem("sokwatch_project_id", projectIdInput.value);
        });

        // Intent selector
        intentSelector.addEventListener("click", (e) => {
            const btn = e.target.closest(".intent-btn");
            if (!btn) return;
            $$(".intent-btn").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            currentIntent = btn.dataset.intent;
        });

        // Form submit
        queryForm.addEventListener("submit", (e) => {
            e.preventDefault();
            handleSubmit();
        });

        // Textarea auto-resize + enter to submit
        queryInput.addEventListener("input", autoResize);
        queryInput.addEventListener("keydown", (e) => {
            if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSubmit();
            }
        });

        // Example queries
        $$(".chat__example").forEach((el) => {
            el.addEventListener("click", () => {
                queryInput.value = el.dataset.query;
                autoResize();
                queryInput.focus();
            });
        });

        // Mobile menu
        if (menuToggle) {
            menuToggle.addEventListener("click", () => {
                sidebar.classList.toggle("open");
            });
        }

        // History
        historyClear.addEventListener("click", () => {
            localStorage.removeItem(HISTORY_KEY);
            renderHistory();
        });

        // Ingest button
        ingestBtn.addEventListener("click", startIngestion);

        // Check ingest status when org/project changes
        orgIdInput.addEventListener("change", checkIngestStatus);
        projectIdInput.addEventListener("change", checkIngestStatus);

        renderHistory();
        checkHealth();
        checkIngestStatus();
    }

    // ── Submit Handler ─────────────────────────────────────
    async function handleSubmit() {
        const question = queryInput.value.trim();
        if (!question || isLoading) return;

        const orgId = orgIdInput.value.trim();
        const projectId = projectIdInput.value.trim();

        if (!orgId || !projectId) {
            showToast("Please enter Organization ID and Project ID", "error");
            return;
        }

        // Hide empty state
        if (chatEmpty) chatEmpty.classList.add("hidden");

        // Add user message
        addMessage("user", question);
        queryInput.value = "";
        autoResize();

        // Save to history
        saveToHistory(question);

        // Show typing indicator
        const typingEl = addTypingIndicator();
        setLoading(true);

        try {
            const response = await sendQuery(question, orgId, projectId);
            typingEl.remove();
            addAssistantMessage(response);
        } catch (err) {
            typingEl.remove();
            addMessage("assistant", `**Error:** ${err.message}`, { isError: true });
            showToast(err.message, "error");
        } finally {
            setLoading(false);
        }
    }

    // ── API Call ───────────────────────────────────────────
    async function sendQuery(question, orgId, projectId) {
        const sources = getSelectedSources();
        const useCorrelateEndpoint =
            currentIntent === "correlation" ||
            (currentIntent === "auto" && hasCorrelationEntities(question));

        let url, body;

        if (useCorrelateEndpoint) {
            url = `${API_BASE}/api/rag/correlate`;
            body = {
                question,
                org_id: orgId,
                project_id: projectId,
                top_k: 10,
            };
            if (sources.length < 4) body.sources = sources;
        } else {
            url = `${API_BASE}/api/rag/query`;
            body = {
                question,
                org_id: orgId,
                project_id: projectId,
                top_k: 5,
            };
            if (currentIntent !== "auto") {
                body.intent = currentIntent;
            }
            if (sources.length < 4) body.sources = sources;
        }

        setStatus("Querying...", false);

        const resp = await fetch(url, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });

        setStatus("Ready", true);

        if (!resp.ok) {
            const err = await resp.json().catch(() => ({ detail: resp.statusText }));
            throw new Error(err.detail || `HTTP ${resp.status}`);
        }

        return resp.json();
    }

    // ── Message Rendering ─────────────────────────────────
    function addMessage(role, content, opts = {}) {
        const msg = document.createElement("div");
        msg.className = `message message--${role}`;

        const avatar = document.createElement("div");
        avatar.className = "message__avatar";
        avatar.textContent = role === "user" ? "U" : "S";

        const body = document.createElement("div");
        body.className = "message__body";

        const bubble = document.createElement("div");
        bubble.className = "message__content";

        if (opts.isError) {
            bubble.style.borderColor = "var(--accent-red)";
        }

        // Render content with entity highlighting
        bubble.innerHTML = renderContent(content);

        body.appendChild(bubble);
        msg.appendChild(avatar);
        msg.appendChild(body);

        chatContainer.appendChild(msg);
        scrollToBottom();
        return msg;
    }

    function addAssistantMessage(response) {
        const msg = document.createElement("div");
        msg.className = "message message--assistant";

        const avatar = document.createElement("div");
        avatar.className = "message__avatar";
        avatar.textContent = "S";

        const body = document.createElement("div");
        body.className = "message__body";

        // Content bubble
        const bubble = document.createElement("div");
        bubble.className = "message__content";
        bubble.innerHTML = renderContent(response.answer || "No answer returned.");

        // Metadata row
        const meta = document.createElement("div");
        meta.className = "message__meta";

        if (response.intent) {
            const intentTag = document.createElement("span");
            intentTag.className = `message__intent message__intent--${response.intent}`;
            intentTag.textContent = response.intent;
            meta.appendChild(intentTag);
        }

        const time = document.createElement("span");
        time.className = "message__time";
        time.textContent = new Date().toLocaleTimeString();
        meta.appendChild(time);

        body.appendChild(bubble);
        body.appendChild(meta);

        // Sources panel
        if (response.sources && response.sources.length > 0) {
            body.appendChild(buildSourcesPanel(response.sources));
        }

        // Entity badges from metadata
        if (response.metadata?.entities) {
            const badges = document.createElement("div");
            badges.style.display = "flex";
            badges.style.gap = "4px";
            badges.style.flexWrap = "wrap";
            badges.style.marginTop = "4px";
            response.metadata.entities.forEach((e) => {
                const badge = document.createElement("span");
                badge.className = `entity-badge entity-badge--${e.type}`;
                badge.textContent = `${e.type}: ${e.value}`;
                badges.appendChild(badge);
            });
            body.appendChild(badges);
        }

        msg.appendChild(avatar);
        msg.appendChild(body);
        chatContainer.appendChild(msg);
        scrollToBottom();
    }

    function addTypingIndicator() {
        const msg = document.createElement("div");
        msg.className = "message message--assistant";

        const avatar = document.createElement("div");
        avatar.className = "message__avatar";
        avatar.textContent = "S";

        const body = document.createElement("div");
        body.className = "message__body";

        const typing = document.createElement("div");
        typing.className = "typing-indicator";
        typing.innerHTML = "<span></span><span></span><span></span>";

        body.appendChild(typing);
        msg.appendChild(avatar);
        msg.appendChild(body);
        chatContainer.appendChild(msg);
        scrollToBottom();
        return msg;
    }

    // ── Sources Panel ──────────────────────────────────────
    function buildSourcesPanel(sources) {
        const panel = document.createElement("div");
        panel.className = "sources-panel";

        const toggle = document.createElement("button");
        toggle.className = "sources-panel__toggle";
        toggle.innerHTML = `
      <span class="sources-panel__toggle-arrow">▶</span>
      ${sources.length} source${sources.length !== 1 ? "s" : ""} cited
    `;

        const list = document.createElement("div");
        list.className = "sources-panel__list";

        toggle.addEventListener("click", () => {
            const arrow = toggle.querySelector(".sources-panel__toggle-arrow");
            arrow.classList.toggle("expanded");
            list.classList.toggle("expanded");
        });

        sources.forEach((src) => {
            const card = document.createElement("div");
            card.className = "source-card";

            const typeClass = src.type ? `source-card__type--${src.type}` : "";
            const scoreText = src.score ? `Score: ${src.score.toFixed(3)}` : "";
            const rowText = src.row_count ? `${src.row_count} rows` : "";

            card.innerHTML = `
        <div class="source-card__header">
          <span class="source-card__type ${typeClass}">${src.type || "source"}</span>
          <span class="source-card__score">${scoreText || rowText}</span>
        </div>
        <div class="source-card__detail">${src.source || "unknown"}</div>
      `;

            if (src.snippet) {
                const snippet = document.createElement("div");
                snippet.className = "source-card__snippet";
                snippet.textContent = src.snippet;
                card.appendChild(snippet);
            }

            list.appendChild(card);
        });

        panel.appendChild(toggle);
        panel.appendChild(list);
        return panel;
    }

    // ── Content Rendering ──────────────────────────────────
    function renderContent(text) {
        if (!text) return "";

        // Escape HTML
        let html = text
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;");

        // Bold: **text**
        html = html.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");

        // Inline code: `code`
        html = html.replace(
            /`([^`]+)`/g,
            '<code style="background:var(--bg-tertiary);padding:1px 5px;border-radius:3px;font-family:var(--font-mono);font-size:12px;">$1</code>'
        );

        // Line breaks
        html = html.replace(/\n/g, "<br>");

        // Highlight entities
        html = highlightEntities(html);

        return html;
    }

    function highlightEntities(html) {
        // IPs
        html = html.replace(
            /\b((?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?))\b/g,
            '<span class="entity-badge entity-badge--ip">$1</span>'
        );

        // CVEs
        html = html.replace(
            /\b(CVE-\d{4}-\d{4,7})\b/gi,
            '<span class="entity-badge entity-badge--cve">$1</span>'
        );

        // MD5 Hashes (32 hex)
        html = html.replace(
            /\b([0-9a-fA-F]{32})\b/g,
            '<span class="entity-badge entity-badge--hash">$1</span>'
        );

        return html;
    }

    // ── Helpers ────────────────────────────────────────────
    function getSelectedSources() {
        const checked = [];
        sourceToggles.querySelectorAll('input[type="checkbox"]:checked').forEach((cb) => {
            checked.push(cb.value);
        });
        return checked;
    }

    function hasCorrelationEntities(query) {
        return ENTITY_PATTERNS.some((p) => p.regex.test(query));
    }

    function scrollToBottom() {
        requestAnimationFrame(() => {
            chatContainer.scrollTop = chatContainer.scrollHeight;
        });
    }

    function autoResize() {
        queryInput.style.height = "auto";
        queryInput.style.height = Math.min(queryInput.scrollHeight, 120) + "px";
    }

    function setLoading(loading) {
        isLoading = loading;
        sendBtn.disabled = loading;
    }

    function setStatus(text, ok) {
        statusText.textContent = text;
        statusDot.className = ok ? "status-dot" : "status-dot status-dot--error";
    }

    // ── Health Check ───────────────────────────────────────
    async function checkHealth() {
        try {
            const resp = await fetch(`${API_BASE}/api/rag/health`);
            if (resp.ok) {
                setStatus("Connected", true);
            } else {
                setStatus("API Error", false);
            }
        } catch {
            setStatus("Disconnected", false);
        }
    }

    // ── Query History ──────────────────────────────────────
    function getHistory() {
        try {
            return JSON.parse(localStorage.getItem(HISTORY_KEY)) || [];
        } catch {
            return [];
        }
    }

    function saveToHistory(query) {
        let history = getHistory();
        // Remove duplicate
        history = history.filter((q) => q !== query);
        history.unshift(query);
        if (history.length > MAX_HISTORY) history = history.slice(0, MAX_HISTORY);
        localStorage.setItem(HISTORY_KEY, JSON.stringify(history));
        renderHistory();
    }

    function renderHistory() {
        const history = getHistory();
        historyList.innerHTML = "";

        if (history.length === 0) {
            historyList.innerHTML =
                '<div style="color:var(--text-muted);font-size:12px;padding:4px;">No recent queries</div>';
            return;
        }

        history.forEach((q) => {
            const item = document.createElement("div");
            item.className = "history-item";
            item.textContent = q;
            item.title = q;
            item.addEventListener("click", () => {
                queryInput.value = q;
                autoResize();
                queryInput.focus();
                // Close mobile sidebar
                sidebar.classList.remove("open");
            });
            historyList.appendChild(item);
        });
    }

    // ── Toast Notification ─────────────────────────────────
    function showToast(message, type = "info") {
        const existing = document.querySelector(".toast");
        if (existing) existing.remove();

        const toast = document.createElement("div");
        toast.className = `toast toast--${type}`;
        toast.textContent = message;
        document.body.appendChild(toast);

        setTimeout(() => {
            toast.style.opacity = "0";
            toast.style.transition = "opacity 300ms";
            setTimeout(() => toast.remove(), 300);
        }, 4000);
    }

    // ── Ingestion ─────────────────────────────────────────
    async function checkIngestStatus() {
        const orgId = orgIdInput.value.trim();
        const projectId = projectIdInput.value.trim();
        if (!orgId || !projectId) {
            ingestStatus.textContent = "";
            ingestStatus.className = "ingest-status";
            return;
        }
        try {
            const resp = await fetch(`${API_BASE}/api/rag/ingest/status?org_id=${encodeURIComponent(orgId)}&project_id=${encodeURIComponent(projectId)}`);
            const data = await resp.json();
            if (data.ingested) {
                ingestStatus.textContent = `✓ ${data.chunk_count} chunks indexed`;
                ingestStatus.className = "ingest-status ingest-status--ok";
            } else {
                ingestStatus.textContent = "No data indexed yet";
                ingestStatus.className = "ingest-status";
            }
        } catch {
            ingestStatus.textContent = "";
        }
    }

    async function startIngestion() {
        if (isIngesting) return;

        const orgId = orgIdInput.value.trim();
        const projectId = projectIdInput.value.trim();

        if (!orgId || !projectId) {
            showToast("Please enter Organization ID and Project ID", "error");
            return;
        }

        isIngesting = true;
        ingestBtn.disabled = true;
        sendBtn.disabled = true;
        progressOverlay.classList.remove("hidden");
        progressLog.innerHTML = "";
        progressBarFill.style.width = "0%";
        progressCounter.textContent = "0 / 0";
        progressFile.textContent = "Scanning bucket...";
        progressDetails.textContent = "";
        setStatus("Indexing...", false);

        try {
            const resp = await fetch(`${API_BASE}/api/rag/ingest`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    org_id: orgId,
                    project_id: projectId,
                }),
            });

            if (!resp.ok) {
                throw new Error(`Server error: ${resp.status}`);
            }

            const reader = resp.body.getReader();
            const decoder = new TextDecoder();
            let buffer = "";

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split("\n");
                buffer = lines.pop() || "";

                for (const line of lines) {
                    if (!line.startsWith("data: ")) continue;
                    try {
                        const evt = JSON.parse(line.slice(6));
                        handleIngestEvent(evt);
                    } catch { /* skip malformed */ }
                }
            }

            // Process remaining buffer
            if (buffer.startsWith("data: ")) {
                try {
                    const evt = JSON.parse(buffer.slice(6));
                    handleIngestEvent(evt);
                } catch { /* skip */ }
            }

        } catch (err) {
            showToast(`Ingestion failed: ${err.message}`, "error");
            addLogItem(`Fatal: ${err.message}`, "err");
        } finally {
            isIngesting = false;
            ingestBtn.disabled = false;
            sendBtn.disabled = false;
            setStatus("Ready", true);
            checkIngestStatus();

            // Auto-hide overlay after 2s on completion
            setTimeout(() => {
                progressOverlay.classList.add("hidden");
            }, 2000);
        }
    }

    function handleIngestEvent(evt) {
        switch (evt.step) {
            case "scanning":
                progressFile.textContent = evt.message;
                if (evt.total) {
                    progressCounter.textContent = `0 / ${evt.total}`;
                    addLogItem(evt.message, "ok");
                }
                break;

            case "processing":
                progressFile.textContent = evt.file;
                progressCounter.textContent = `${evt.current} / ${evt.total}`;
                progressBarFill.style.width = `${(evt.current / evt.total) * 100}%`;

                if (evt.status === "done") {
                    const detail = evt.chunks > 0 ? `${evt.chunks} chunks` : "empty";
                    addLogItem(`✓ ${evt.file} — ${detail}`, "ok");
                    progressDetails.textContent = `${evt.chunks} chunks created`;
                } else if (evt.status === "started") {
                    progressDetails.textContent = `Processing ${evt.file}...`;
                }
                break;

            case "error":
                if (evt.fatal) {
                    progressFile.textContent = "Fatal error";
                    addLogItem(`✗ ${evt.message}`, "err");
                } else {
                    addLogItem(`✗ ${evt.file} — ${evt.error}`, "err");
                    progressBarFill.style.width = `${(evt.current / evt.total) * 100}%`;
                }
                break;

            case "complete":
                progressFile.textContent = "Indexing complete!";
                progressBarFill.style.width = "100%";
                progressCounter.textContent = `${evt.successful} / ${evt.total_files}`;
                progressDetails.textContent = `${evt.total_chunks} chunks • ${evt.successful} ok • ${evt.failed} failed`;
                addLogItem(`Done: ${evt.total_chunks} chunks from ${evt.total_files} files`, "ok");
                showToast(`Indexed ${evt.total_chunks} chunks from ${evt.total_files} files`, "success");
                break;
        }
    }

    function addLogItem(text, type) {
        const item = document.createElement("div");
        item.className = `progress-log__item progress-log__item--${type}`;
        item.textContent = text;
        progressLog.appendChild(item);
        progressLog.scrollTop = progressLog.scrollHeight;
    }

    // ── Boot ───────────────────────────────────────────────
    init();
})();
