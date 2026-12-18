"use strict";
const $ = (id) => document.getElementById(id);
const state = {
  busy: false, ready: false, trace: [], provider: "LLM", configNotice: "",
  limits: null, fixRunId: null, projects: [], project: null, chat: null,
  traces: new Map(), folder: null, folderRequest: 0,
  selectedTask: null, contextBase: null, projectFiles: new Map(),
  projectFileSizes: new Map(), taskResults: new Map(), pendingMessage: "", runControl: null,
};
const storageKey = "harness.projects.v1";
const issuePlaceholder = "Mô tả việc bạn muốn làm hoặc đặt câu hỏi…";
const nodes = {
  sanitize: "Kiểm tra issue",
  gather: "Đối chiếu repository",
  investigate: "Agent điều tra",
  validate: "Xác minh ticket",
  decide_route: "Định tuyến",
  handle_ask_user: "Hỏi bổ sung",
  handle_reject: "Từ chối issue",
  handle_fix: "Bàn giao: fix",
  handle_answer: "Hỏi đáp codebase (UC-02)",
  retrieve: "Truy xuất RAG & rerank",
  answer_qa: "Đọc code & trả lời",
  validate_citations: "Xác minh trích dẫn",
  finalize: "Hoàn tất trích dẫn",
  handle_implement: "Bàn giao: implement",
  fail: "Dừng do lỗi",
};
function el(tag, className, text) {
  const item = document.createElement(tag);
  if (className) item.className = className;
  if (text !== undefined) item.textContent = text;
  return item;
}
function scrollChat() {
  const box = $("messages");
  box.scrollTop = box.scrollHeight;
}
function bubble(role, text = "", extra = "") {
  $("empty-chat")?.remove();
  const box = el("article", `message ${role} ${extra}`);
  box.append(el("span", "message-avatar", role === "user" ? "B" : "⌘"));
  const body = el("div", "message-content");
  body.append(
    el("span", "message-name", role === "user" ? "Bạn" : "Trợ lý"),
    el("p", "message-text", text),
  );
  box.append(body);
  $("messages").append(box);
  scrollChat();
  return body;
}
function syncSendButton() {
  const control = state.runControl;
  const button = $("send");
  const label = control ? (control.stopping ? "Đang dừng…" : "Dừng tác vụ") : "Gửi tin nhắn";
  button.type = control ? "button" : "submit";
  button.title = label;
  button.setAttribute("aria-label", label);
  button.querySelector("path").setAttribute("d", control ? "M7 7h10v10H7z" : "M12 19V5m-6 6 6-6 6 6");
  button.disabled = control ? control.stopping : state.busy || !state.chat || !state.ready;
}
function setRunControl(response, task = null) {
  const runId = response.headers.get("x-run-id");
  state.runControl = runId ? {
    task, stopping: false, stopPath: "/api/runs/" + encodeURIComponent(runId) + "/stop",
  } : null;
  syncSendButton();
}
function clearRunControl() {
  state.runControl = null;
  syncSendButton();
}
function busy(value) {
  state.busy = value;
  $("message").disabled = value || !state.chat;
  if ($("add-context-btn")) $("add-context-btn").disabled = value || !state.chat;
  syncSendButton();
  $("new-chat").disabled = value || !state.project;
  $("open-project").disabled = value;
  $("open-unit-tests").disabled = value || !state.project || !state.ready;
  if ($("open-log-triage")) $("open-log-triage").disabled = value || !state.project || !state.ready;
  document.querySelectorAll(".review-action, .chat-approval-input").forEach((node) => { node.disabled = value; });
  $("chat-form").setAttribute("aria-busy", String(value));
  $("project-list").querySelectorAll("button").forEach((button) => {
    button.disabled = value;
  });
  document.querySelectorAll(".fix-start").forEach((button) => {
    button.disabled = value || !state.ready;
  });
}
const contextLabels = {
  chat: "Tin nhắn",
  tools: "Khác / Tool schemas",
  system_prompt: "Câu lệnh hệ thống",
  files: "Tệp dự án",
  skill: "Skills",
};
const tokenNumber = new Intl.NumberFormat("vi-VN");
const oneDecimalNumber = new Intl.NumberFormat("vi-VN", {
  minimumFractionDigits: 0,
  maximumFractionDigits: 1,
});
const fixedOneDecimal = new Intl.NumberFormat("vi-VN", {
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});
const fixedTwoDecimals = new Intl.NumberFormat("vi-VN", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});
function formatCompactTokens(count, { exactUnder10k = false } = {}) {
  const safe = Math.max(0, Math.round(count || 0));
  if (!safe || safe < 1000 || (exactUnder10k && safe < 10_000)) return tokenNumber.format(safe);
  if (safe >= 1_000_000) {
    if (Math.abs(safe - 1_048_576) <= 50_000) return "1 Tr";
    return oneDecimalNumber.format(safe / 1_000_000) + " Tr";
  }
  if (safe >= 100_000) return tokenNumber.format(Math.round(safe / 1000)) + " N";
  return fixedOneDecimal.format(safe / 1000) + " N";
}
function formatWindowPct(count, windowTokens, { header = false } = {}) {
  if (!count || !windowTokens) return "0%";
  const pct = Math.min(100, (count / windowTokens) * 100);
  if (pct < 0.01) return "<0,01%";
  if (pct < 1) return fixedTwoDecimals.format(pct) + "%";
  if (pct >= 10) return Math.round(pct) + "%";
  return (header ? oneDecimalNumber : fixedOneDecimal).format(pct) + "%";
}
function extractDiffPaths(patchText) {
  if (!patchText || typeof patchText !== "string") return [];
  const paths = [];
  for (const line of patchText.split("\n")) {
    if (line.startsWith("+++ b/")) paths.push(line.slice(6).trim());
    else if (line.startsWith("--- a/")) paths.push(line.slice(6).trim());
  }
  return paths;
}
function workingSetFilesForChat(chat) {
  const list = chat?.readContextFiles || [];
  return list.slice(-8);
}
function formatAssistantTurnContent(turn, { includeDiffs = true } = {}) {
  const report = turn?.result?.report;
  if (report && typeof report === "object") {
    const parts = [`[UC8 · ${report.category}]: ${report.root_cause}`];
    if (report.affected_files?.length) parts.push(`File liên quan: ${report.affected_files.join(", ")}`);
    if (report.recommended_action) parts.push(`Hướng xử lý: ${report.recommended_action}`);
    return parts.join("\n").trim();
  }
  if (turn?.result?.reply) return turn.result.reply;
  const ticket = turn?.result?.ticket;
  const parts = [];
  if (turn?.result?.answer_text) {
    parts.push(`[UC2]: ${turn.result.answer_text.slice(0, 1500)}`);
    if (turn.result.answer?.citations?.length) {
      const cites = turn.result.answer.citations.map((c) => `${c.path}:L${c.start_line}-L${c.end_line}`);
      parts.push(`Trích dẫn: ${cites.join(", ")}`);
    }
  } else {
    parts.push(ticket?.summary || "Đã phân loại issue.");
    if (ticket?.affected_files?.length) parts.push(`File liên quan: ${ticket.affected_files.join(", ")}`);
    if (turn?.result?.questions?.length) parts.push(`Câu hỏi bổ sung:\n${turn.result.questions.join("\n")}`);
  }
  const fix = turn?.fix;
  if (fix && typeof fix === "object") {
    parts.push(`[UC3 · ${statusLabel(fix.status)}]: ${fixResultText(fix)}`);
    const lastAttempt = fix.attempts?.at(-1);
    if (lastAttempt?.hypothesis) parts.push(`Chẩn đoán UC3: ${lastAttempt.hypothesis}`);
    if (lastAttempt?.patch_summary) parts.push(lastAttempt.patch_summary);
    if (fix.failure_report?.rejected_hypotheses?.length) {
      parts.push(`Giả thuyết đã loại: ${fix.failure_report.rejected_hypotheses.join("; ")}`);
    }
    if (includeDiffs && fix.diff) parts.push(`Bản vá UC3:\n${fix.diff.slice(0, 2000)}`);
    if (includeDiffs && fix.test_diff) parts.push(`Test tái hiện UC3:\n${fix.test_diff.slice(0, 1200)}`);
  }
  const featureRes = turn?.result?.run_id ? state.taskResults.get(turn.result.run_id) : null;
  if (featureRes && typeof featureRes === "object") {
    parts.push(`[UC4 · ${taskStatus(featureRes.status)}]: ${featureRes.message || ""}`);
    const doneSteps = (featureRes.task?.steps || [])
      .filter((s) => s.status === "done")
      .map((s) => s.name);
    if (doneSteps.length) parts.push(`Bước đã xong: ${doneSteps.join(", ")}`);
    if (includeDiffs && featureRes.diff) parts.push(`Diff UC4:\n${featureRes.diff.slice(0, 2000)}`);
  }
  return parts.filter(Boolean).join("\n").trim();
}
function buildChatHistory(turns = [], reserveChars = 0) {
  const maxContextChars = Math.max(0, 19_200 - Math.max(0, reserveChars));
  const build = (includeDiffs, compactSummaryOnly = false) =>
    turns.slice(-10).flatMap((turn) => [
      { role: "user", content: turn.message },
      {
        role: "assistant",
        content: compactSummaryOnly
          ? (turn.result?.reply || `${turn.result?.ticket?.summary || "Đã phân loại issue."}${turn.result?.questions?.length ? `\nCâu hỏi bổ sung:\n${turn.result.questions.join("\n")}` : ""}`).trim()
          : formatAssistantTurnContent(turn, { includeDiffs }),
      },
    ]);
  const measure = (items) =>
    items
      .map((item) => `${item.role === "user" ? "Người dùng" : "Trợ lý"}: ${item.content}`)
      .join("\n\n").length;
  let history = build(true, false);
  if (measure(history) > maxContextChars) history = build(false, false);
  if (measure(history) > maxContextChars) history = build(false, true);
  while (history.length && measure(history) > maxContextChars) {
    history = history.slice(2);
  }
  return history;
}
function renderContextInspector() {
  const historyPanel = $("context-history");
  const requestPanel = $("context-request");
  historyPanel.replaceChildren();
  const draft = $("message").value.trim() || state.pendingMessage.trim();
  const turns = state.chat?.turns || [];
  const pendingFiles = state.chat?.pendingContextFiles || [];
  const sentFiles = state.chat?.sentContextFiles || [];
  const history = buildChatHistory(turns, draft ? draft.length + 30 : 0);
  if (history.length < turns.length * 2) {
    historyPanel.append(el("p", "", `Giữ ${history.length}/${turns.length * 2} tin nhắn đã lưu cho lượt tiếp theo.`));
  }
  if (draft) history.push({ role: "user", content: draft });
  if (!history.length && !pendingFiles.length) historyPanel.append(el("p", "", "Chưa có tin nhắn."));
  for (const [index, item] of history.entries()) {
    const message = el("article", "context-message");
    const role = item.role === "user" ? "Bạn" : "Trợ lý";
    const draftLabel = draft && index === history.length - 1
      ? (state.pendingMessage ? " · Tin nhắn đang gửi" : " · Bản nháp")
      : "";
    message.append(el("strong", "", role + draftLabel), el("p", "", item.content));
    historyPanel.append(message);
  }
  for (const file of pendingFiles) {
    const card = el("details", "context-message");
    card.open = true;
    card.append(
      el("summary", "", `Tệp ngữ cảnh đính kèm · ${file.name} (${tokenNumber.format(file.chars || file.markdown?.length || 0)} ký tự)`),
      el("p", "", file.markdown || ""),
    );
    historyPanel.append(card);
  }
  if (sentFiles.length) {
    historyPanel.append(
      el("p", "result-meta", `Đã gửi trong đoạn chat này (không gửi trùng): ${sentFiles.join(", ")}`),
    );
  }
  const readFiles = workingSetFilesForChat(state.chat);
  if (readFiles.length) {
    const readCard = el("details", "context-message");
    readCard.open = true;
    const totalChars = readFiles.reduce((sum, item) => sum + (item.chars || 0), 0);
    readCard.append(
      el("summary", "", `Working Set gửi kèm (${readFiles.length}/8 tệp gần nhất · ${tokenNumber.format(totalChars)} ký tự)`),
    );
    const list = el("ol", "context-request-items");
    for (const item of readFiles) {
      list.append(el("li", "", `${item.path} · ${tokenNumber.format(item.chars || 0)} ký tự`));
    }
    readCard.append(list);
    historyPanel.append(readCard);
  }
  requestPanel.replaceChildren();
  const snapshot = state.chat?.latestContext;
  if (!snapshot) {
    requestPanel.append(el("p", "", "Chưa có dữ liệu từ một lần gọi model trong cuộc chat này."));
    return;
  }
  const { contents, input, purpose } = snapshot;
  const title = purpose === "context_compaction" ? "Lần gọi tóm tắt ngữ cảnh" : "Lần gọi xử lý";
  requestPanel.append(el("p", "", title + (input > 0 ? ` · ${tokenNumber.format(input)} token đầu vào` : "")));
  const roles = {
    system: "Chỉ dẫn hệ thống", user: "Yêu cầu và ngữ cảnh kèm theo",
    assistant: "Trợ lý", tool: "Kết quả công cụ",
  };
  const list = el("ol", "context-request-items");
  for (const item of contents.messages) {
    const details = [item.tool, item.path, ...(item.calls || [])].filter(Boolean);
    list.append(el("li", "", [roles[item.role] || item.role, ...details,
      `${tokenNumber.format(item.chars)} ký tự`].join(" · ")));
  }
  requestPanel.append(list);
  if (contents.tools.length) requestPanel.append(el("p", "", "Công cụ được gửi kèm · " + contents.tools.join(", ")));
}
function detectMentionedProjectFiles(text, fileSizes) {
  if (!text || !fileSizes) return [];
  const matches = text.match(/[\w./\\-]+\.(?:py|pyi|md|rst|txt|toml|cfg|ini|ya?ml|json)\b/g) || [];
  const found = [];
  for (const raw of matches) {
    const norm = raw.replaceAll("\\", "/").replace(/^\.\//, "");
    if (fileSizes[norm] !== undefined) found.push(norm);
  }
  return found;
}
function computeStoredContext() {
  if (!state.project || !state.chat) return null;
  const base = state.contextBase || {
    system_chars: 4250, tools_chars: 5200, skill_chars: 0, skills_chars: {},
    files_chars: 0, max_chat_chars: 20000, context_window_tokens: 1_000_000,
    loop_token_budget: 2_000_000,
  };
  const turns = state.chat.turns || [];
  const liveDraft = $("message")?.value.trim() || "";
  const draft = liveDraft || state.pendingMessage.trim();
  const windowTokens = state.limits?.context_window_tokens || base.context_window_tokens || 1_000_000;
  const latest = !liveDraft && state.trace.findLast((event) => event.kind === "llm.call"
    && event.input_tokens > 0 && event.context_by_source);
  if (latest) {
    const { chat, system_prompt, files, skill, other } = latest.context_by_source;
    return { totalTokens: latest.input_tokens, windowTokens,
      breakdown: { chat, system_prompt, files, skill, tools: other }, estimated: false };
  }
  const history = buildChatHistory(turns, draft ? draft.length + 30 : 0);
  const savedChatText = history
    .map((item) => `${item.role === "user" ? "Người dùng" : "Trợ lý"}: ${item.content}`)
    .join("\n\n");
  const fullChatText = savedChatText && draft
    ? `${savedChatText}\n\nTin nhắn mới nhất của người dùng: ${draft}`
    : savedChatText || draft;
  const firstLine = draft.split("\n")[0].slice(0, 300);

  const fileSizes = state.projectFileSizes.get(state.project.path) || {};
  const baseFilesChars = state.projectFiles.get(state.project.path) ?? base.files_chars ?? 0;
  const workingSetChars = workingSetFilesForChat(state.chat).reduce(
    (sum, item) => sum + (fileSizes[item.path] ?? item.chars ?? item.path.length + 120),
    0,
  );
  const pendingAttachChars = (state.chat.pendingContextFiles || []).reduce(
    (sum, item) => sum + (item.chars || item.markdown?.length || 0),
    0,
  );
  const filesChars = baseFilesChars + workingSetChars + pendingAttachChars;
  const activeSkillChars = base.skill_chars || 0;
  const systemChars = base.system_chars || 0;
  const toolsChars = base.tools_chars ?? base.other_chars ?? 0;
  const chatPromptChars = fullChatText.length + firstLine.length;
  const totalSize = Math.max(
    1,
    systemChars + toolsChars + activeSkillChars + filesChars + chatPromptChars,
  );
  const totalTokens = Math.floor(totalSize / 3.5) + 1;
  const breakdown = {
    chat: Math.floor((totalTokens * chatPromptChars) / totalSize),
    system_prompt: Math.floor((totalTokens * systemChars) / totalSize),
    files: Math.floor((totalTokens * filesChars) / totalSize),
    skill: Math.floor((totalTokens * activeSkillChars) / totalSize),
  };
  breakdown.tools = Math.max(
    0,
    totalTokens - (breakdown.chat + breakdown.system_prompt + breakdown.files + breakdown.skill),
  );
  return {
    totalTokens,
    windowTokens,
    breakdown,
    estimated: true,
  };
}
function computeLoopCup() {
  const events = state.trace || [];
  const configBudget = state.contextBase?.loop_token_budget ?? state.limits?.max_tokens ?? null;
  if (state.fixRunId) {
    const saved = state.chat?.turns.find((turn) => turn.fix?.run_id === state.fixRunId)?.fix;
    const threshold = saved?.limits ? saved.limits.max_tokens : (state.limits?.max_tokens ?? configBudget);
    const recorded = events.reduce((total, event) =>
      event.kind === "llm.call" && event.run_id === state.fixRunId
        ? total + (event.input_tokens || 0) + (event.output_tokens || 0) : total, 0);
    const used = Math.max(recorded, (saved?.totals?.input_tokens || 0) + (saved?.totals?.output_tokens || 0));
    const hasCap = typeof threshold === "number" && threshold > 0;
    const pct = hasCap ? Math.min(100, (used * 100) / threshold) : 0;
    const note = hasCap
      ? `${tokenNumber.format(used)} / ${tokenNumber.format(threshold)} token`
      : `${tokenNumber.format(used)} token đã dùng`;
    return { pct, stage: "UC3 · Toàn lượt", title: "Token toàn lượt", note, hitLimit: hasCap && pct >= 90 };
  }
  if (!events.length) {
    return { pct: 0, stage: "Sẵn sàng", note: "Đầy ly khi chạm ngưỡng loop", hitLimit: false };
  }
  const latestRunEv = events.findLast((ev) => ev.run_id && (ev.kind === "run.start" || ev.kind === "llm.call"));
  const activeRunId = latestRunEv?.run_id || null;
  const runEvents = activeRunId ? events.filter((ev) => ev.run_id === activeRunId) : events;
  const budgetEv = runEvents.findLast((ev) => ev.kind === "feature.agent_budget") || null;
  const featureBudget = Boolean(budgetEv);
  const budget = featureBudget ? budgetEv.max_tokens : configBudget;
  let usedTokens = 0;
  let hitLimit = false;
  for (const ev of runEvents) {
    if (ev.kind === "llm.call") {
      usedTokens += (ev.input_tokens || 0) + (ev.output_tokens || 0);
    }
    if (
      ev.kind === "agent.patch_only" ||
      (ev.kind === "guard.block" && ev.rule_id === "budget") ||
      (typeof ev.error === "string" && /budget|max_tokens/i.test(ev.error))
    ) {
      hitLimit = true;
    }
  }
  const workflows = [...new Set(runEvents.filter((ev) => ev.kind === "run.start" && ev.workflow).map((ev) => ev.workflow))];
  let stageLabel = "Vòng lặp Agent";
  if (featureBudget) {
    stageLabel = Number.isInteger(budgetEv.step_index)
      ? `UC4 · Bước ${budgetEv.step_index + 1}`
      : budgetEv.phase === "submit_feature_step" ? "UC4 · Sửa hồi quy" : "UC4 · Lập kế hoạch";
  } else if (workflows.includes("triage") && workflows.includes("uc02_answer")) {
    stageLabel = "UC1 → UC2 · Toàn lượt";
  } else if (workflows.length) {
    stageLabel = `${workflowLabel(workflows.at(-1))} · Toàn lượt`;
  }
  const hasCap = typeof budget === "number" && budget > 0;
  let rawPct = hasCap ? (usedTokens / budget) * 100 : 0;
  if (hasCap && usedTokens > 0 && rawPct < 4) rawPct = 4;
  const pct = hasCap ? (hitLimit && rawPct >= 95 ? 100 : Math.min(100, rawPct)) : 0;
  const note = hasCap
    ? `${tokenNumber.format(usedTokens)} / ${tokenNumber.format(budget)} token`
    : `${tokenNumber.format(usedTokens)} token đã dùng`;
  return { pct, stage: stageLabel, title: "Token toàn lượt", note, hitLimit: hasCap && pct >= 90 };
}
function renderLoopCup() {
  const liquid = $("loop-liquid");
  if (!liquid) return;
  const { pct, stage, note, title = "Mức tải 1 Loop" } = computeLoopCup();
  const rounded = Math.round(pct);
  liquid.style.height = `${pct.toFixed(1)}%`;
  liquid.classList.toggle("is-warm", pct >= 65 && pct < 88);
  liquid.classList.toggle("is-full", pct >= 88);
  $("loop-pct").textContent = `${rounded}%`;
  $("loop-stage").textContent = stage;
  $("loop-title").textContent = title;
  $("loop-note").textContent = note;
}
function renderContextMeter() {
  const snapshot = computeStoredContext();
  const split = $("context-split");
  const empty = $("context-empty");
  const meter = $("context-meter");
  if (split) split.hidden = !snapshot;
  if (empty) empty.hidden = Boolean(snapshot);
  meter.hidden = !snapshot;
  if ($("context-dialog").open) renderContextInspector();
  renderLoopCup();
  if (!snapshot) return;
  const { totalTokens, windowTokens, breakdown, estimated } = snapshot;
  const usedDisplay = formatCompactTokens(totalTokens, { exactUnder10k: true });
  const windowDisplay = formatCompactTokens(windowTokens);
  const summaryRatio = `${usedDisplay} / ${windowDisplay}`;
  const source = estimated ? "Ước tính" : "Input lượt gọi gần nhất";
  const exactTooltip = `${source} · ${tokenNumber.format(totalTokens)} / ${tokenNumber.format(windowTokens)} token`;
  $("context-input").textContent = summaryRatio;
  $("context-input").title = exactTooltip;
  $("context-call").textContent = (estimated ? "Ước tính" : "Lượt gần nhất") + " · "
    + formatWindowPct(totalTokens, windowTokens, { header: true });
  $("context-window").textContent = summaryRatio;
  $("context-window").title = exactTooltip;
  const bar = $("context-bar");
  const rows = $("context-sources");
  bar.hidden = rows.hidden = false;
  bar.replaceChildren();
  rows.replaceChildren();
  const scale = totalTokens > windowTokens ? windowTokens / totalTokens : 1;
  for (const [key, label] of Object.entries(contextLabels)) {
    const count = breakdown[key] || 0;
    const color = "context-" + key;
    if (count > 0 && windowTokens > 0) {
      const segment = el("span", color);
      segment.style.width = `${Math.max(0.35, (count / windowTokens) * 100 * scale)}%`;
      bar.append(segment);
    }
    const name = el("dt", "", label);
    name.prepend(el("span", "context-dot " + color));
    const metrics = el("dd");
    const countEl = el("span", "context-count", formatCompactTokens(count, { exactUnder10k: true }));
    countEl.title = `${tokenNumber.format(count)} token`;
    const pctEl = el("span", "context-pct", formatWindowPct(count, windowTokens));
    metrics.append(countEl, pctEl);
    const row = el("div");
    row.append(name, metrics);
    rows.append(row);
  }
}
async function loadProjectContext(project, force = false) {
  if (!project?.path) return;
  if (!force && state.projectFiles.has(project.path)) return;
  try {
    const response = await fetch("/api/project-context", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: project.path }),
    });
    if (!response.ok) return;
    const data = await response.json();
    if (typeof data?.files_chars === "number") {
      state.projectFiles.set(project.path, data.files_chars);
      if (data.file_sizes && typeof data.file_sizes === "object") {
        state.projectFileSizes.set(project.path, data.file_sizes);
      }
      if (state.project?.path === project.path) renderContextMeter();
    }
  } catch {
    // Fall back to base config estimate when offline.
  }
}
function submissionTraceLabel(event) {
  let tool = event.submission_tool;
  if (!tool) {
    const stage = state.trace.findLast((entry) => entry.run_id === event.run_id &&
      ["feature.step.started", "feature.run.start", "feature.resume"].includes(entry.kind));
    if (stage) {
      tool = stage.kind === "feature.step.started" ? "submit_feature_step" : "submit_feature_plan";
    }
  }
  const truncated = event.reason === "output_limit" ||
    (!event.reason && /hết token đầu ra/i.test(event.errors || ""));
  if (tool === "submit_feature_plan") {
    return truncated ? "UC4 · Phản hồi kế hoạch bị cắt" : "UC4 · Kế hoạch chưa hợp lệ";
  }
  if (tool === "submit_feature_step") {
    return truncated ? "UC4 · Phản hồi ở bước triển khai bị cắt" : "UC4 · Đề xuất cho bước hiện tại chưa hợp lệ";
  }
  if (truncated) return "Phản hồi của model bị cắt";
  if (tool === "submit_ticket") return "Kết quả phân tích chưa hợp lệ";
  if (event.run_id === state.fixRunId) return "Bài nộp UC3 chưa hợp lệ";
  return "Kết quả nộp chưa hợp lệ";
}

function trace(event) {
  state.trace.push(event);
  const latestContext = state.chat?.latestContext;
  if (state.chat && event.kind === "llm.call" && event.context_contents
      && (!latestContext?.at || event.ts >= latestContext.at)) {
    state.chat.latestContext = {
      contents: event.context_contents, input: event.input_tokens, purpose: event.purpose, at: event.ts,
    };
  }
  $("trace-list").querySelector(".trace-empty")?.remove();
  let title = event.kind;
  let info = "";
  if (event.kind.startsWith("node."))
    title = `${event.error ? "!" : event.kind.endsWith("start") ? "→" : "✓"} ${nodes[event.name] || fixNodes[event.name] || event.name}`;
  else if (event.kind === "tool.call") {
    title = `${event.ok ? "✓" : "!"} ${event.name}`;
    info = event.arguments?.path || event.arguments?.pattern || "";
  } else if (event.kind === "llm.call") {
    title = state.provider;
    info = `${event.input_tokens || 0} input · ${event.output_tokens || 0} output tokens`;
  } else if (event.kind === "llm.request") {
    title = "Gửi yêu cầu tới " + state.provider;
    if (event.attempt) info = `Lần ${event.attempt} · chờ tối đa ${Math.ceil(event.timeout_seconds)} giây`;
    if (event.max_tokens) info += ` · trần ${tokenNumber.format(event.max_tokens)} token đầu ra`;
  } else if (event.kind === "llm.output_budget_retry") {
    title = "Tăng giới hạn đầu ra để thử lại";
    info = tokenNumber.format(event.previous_limit) + " → " + tokenNumber.format(event.next_limit) + " token";
  } else if (event.kind === "agent.context.compacted") {
    title = "Đã rút gọn ngữ cảnh gửi model";
    info = tokenNumber.format(event.before) + " → " + tokenNumber.format(event.after) + " token";
  } else if (event.kind === "context.compacted") {
    title = "Đã tóm tắt tiến độ tác vụ";
  } else if (event.kind === "llm.timeout") {
    title = "Hết thời gian chờ " + state.provider;
    if (event.retry) info = "Thử lại một lần";
  } else if (event.kind === "route.taken") {
    title = `↳ ${event.route}`;
  } else if (event.kind === "chat.log_detected") {
    title = "Phát hiện log lỗi → UC8 phân tích trước UC1";
  } else if (event.kind === "chat.log_route") {
    title = `UC8 → UC1 · ${event.category}`;
    info = event.fix_allowed ? "có thể chuyển UC3" : "không chuyển UC3 (không phải lỗi code)";
  } else if (event.kind === "skill.load") {
    title = "Nạp skill · " + event.name;
    info = event.stage || "";
  } else if (event.kind.startsWith("environment.")) {
    title = {
      "environment.prepare": "Kiểm tra môi trường pytest",
      "environment.build": "Đang cài pytest vào image Docker",
      "environment.ready": "Môi trường pytest sẵn sàng",
      "environment.error": "Lỗi chuẩn bị môi trường pytest",
    }[event.kind] || event.kind;
    info = event.message || event.image || "";
    if (event.run_id === state.fixRunId) $("fix-stage").textContent = "UC3 · " + title;
  } else if (event.kind === "submit.invalid") {
    title = submissionTraceLabel(event);
  } else if (event.kind === "agent.patch_ready_for_tests") {
    title = "Đã áp bản vá, chuyển sang kiểm thử";
  } else if (event.kind === "injection.suspected") {
    title = "Phát hiện chỉ dẫn đáng ngờ";
    info = event.rule || "";
  } else if (event.kind === "run.start") {
    title = "Bắt đầu " + workflowLabel(event.workflow);
  } else if (event.kind === "run.end") {
    title = "Kết thúc " + workflowLabel(event.workflow);
    info = event.status;
  } else if (event.kind.startsWith("approval.")) {
    title = "UC5 · " + (approvalEvents[event.kind.slice(9)] || event.kind.slice(9));
    info = event.reason || "";
  } else if (event.kind.startsWith("feature.") || event.kind.startsWith("unit_tests.")) {
    title = taskEvents[event.kind] || event.kind;
    info = Number.isInteger(event.step_index) ? "Bước " + (event.step_index + 1) : event.detail || "";
    if (event.kind === "feature.output_limit_retry") {
      info = tokenNumber.format(event.previous_limit) + " → " + tokenNumber.format(event.next_limit) + " token";
    }
    if (event.kind === "feature.agent_budget") {
      info = "Rút gọn từ " + tokenNumber.format(event.compaction_threshold) + " token đầu vào";
    } else if (state.busy && state.selectedTask) {
      $("fix-stage").textContent = title;
      if (event.kind.startsWith("feature.")) updateLivePlan(event);
    }
  } else if (event.kind.startsWith("bugfix.")) {
    title = fixEvents[event.kind] || event.kind;
    info = event.iteration ? `Vòng ${event.iteration}` : event.detail || "";
    if (event.kind === "bugfix.patch_recovery") info = `${event.path} · dòng ${event.line}`;
    if (event.kind === "bugfix.test_recovery") info = event.path || "";
  } else if (event.detail) info = event.detail;
  const item = el(
    "li",
    event.error
      ? "trace-error"
      : event.kind.startsWith("guard.") || event.kind === "submit.invalid"
        ? "trace-warning"
        : "",
  );
  item.append(el("span", "trace-seq", String(event.seq).padStart(2, "0")));
  const content = el("div", "trace-item");
  content.append(el("span", "trace-kind", title));
  if (info) content.append(el("span", "trace-info", info));
  if (event.kind === "tool.call" || event.error || event.errors || event.kind.startsWith("bugfix.") || event.kind.startsWith("guard.")
      || event.kind.startsWith("approval.") || event.kind.startsWith("feature.") || event.kind === "skill.load") {
    const details = el("details");
    details.append(
      el("summary", "", "Chi tiết"),
      el(
        "pre",
        "",
        JSON.stringify(
          event.kind === "tool.call" ? { arguments: event.arguments, result: event.result, error: event.error } : event,
          null,
          2,
        ),
      ),
    );
    content.append(details);
  }
  item.append(content);
  if (event.duration_ms !== undefined)
    item.append(
      el("span", "trace-duration", `${Math.round(event.duration_ms)}ms`),
    );
  $("trace-list").append(item);
  $("trace-list").scrollTop = $("trace-list").scrollHeight;
  if (
    event.kind === "agent.start" ||
    event.kind === "agent.end" ||
    event.kind === "run.start" ||
    event.kind === "run.end" ||
    event.kind === "agent.patch_only"
  ) {
    renderLoopCup();
  }
  if (state.chat && event.kind === "tool.call" && event.name === "read_file" && event.ok && event.arguments?.path) {
    const rel = String(event.arguments.path).replaceAll("\\", "/").replace(/^\.\//, "");
    const readFiles = state.chat.readContextFiles ??= [];
    if (rel) {
      const fileSizes = state.project ? (state.projectFileSizes.get(state.project.path) || {}) : {};
      const chars = fileSizes[rel] ?? (typeof event.result === "string" ? event.result.length : rel.length + 120);
      const existing = readFiles.findIndex((item) => item.path.toLowerCase() === rel.toLowerCase());
      if (existing >= 0) readFiles.splice(existing, 1);
      readFiles.push({ path: rel, chars });
      saveProjects();
    }
  }
  if (
    event.kind === "llm.call" ||
    event.kind === "skill.load" ||
    (event.kind === "tool.call" && event.name === "read_file" && event.ok)
  ) {
    renderContextMeter();
  }
  if (event.run_id === state.fixRunId) updateFixProgress(event);
}
function addList(parent, title, values, ordered = false) {
  if (!values?.length) return;
  parent.append(el("h3", "", title));
  const list = el(ordered ? "ol" : "ul");
  for (const text of values) list.append(el("li", "", text));
  parent.append(list);
}
const LOG_CATEGORY_LABELS = {
  code_bug: "lỗi code",
  bad_test: "test viết sai",
  flaky_test: "test chập chờn",
  environment_dependency: "lỗi môi trường / thiếu thư viện",
};
function appendLogDiagnosis(body, result) {
  const log = result.log_triage;
  const r = log?.report;
  if (!log) return;
  const box = el("details", "result-details");
  box.open = true;
  box.append(el("summary", "", "Chẩn đoán log · UC8 (chạy trước UC1)"));
  if (!r) {
    box.append(el("p", "", "UC8 chưa chẩn đoán được log này; UC1 phân loại từ nội dung gốc."));
    body.append(box);
    return;
  }
  const lines = [
    `Loại lỗi: ${LOG_CATEGORY_LABELS[r.category] || r.category}`,
    `Nguyên nhân: ${r.root_cause}`,
    `Tệp liên quan: ${(r.affected_files || []).join(", ") || "(không có)"}`,
    `Đề xuất xử lý: ${r.recommended_action}`,
    ...(r.rerun_command ? [`Lệnh chạy lại có kiểm soát: ${r.rerun_command}`] : []),
    ...(log.compressed ? [`Rút gọn log: ${log.compressed.original_lines} → ${log.compressed.kept_lines} dòng`] : []),
    ...((log.past_matches || []).length ? [`Khớp lỗi đã gặp: ` + log.past_matches.map((m) => `#${m.incident_id} ${m.root_cause}`).join(" | ")] : []),
  ];
  box.append(el("pre", "chat-approval-content", lines.join("\n")));
  if (r.category !== "code_bug") {
    box.append(el("p", "fix-hint",
      `Đây là ${LOG_CATEGORY_LABELS[r.category] || r.category}, không phải lỗi code nên không chuyển sang UC3. Làm theo đề xuất xử lý ở trên.`));
  }
  body.append(box);
}
function renderResult(result, body, fix = null) {
  appendLogDiagnosis(body, result);
  if (result.reply) {
    body.querySelector(".message-name").textContent = "Trợ lý";
    body.querySelector(".message-text").textContent = result.reply;
    return;
  }
  if (result.status === "error" || !result.ticket)
    throw new Error(result.error || "Không nhận được ticket hợp lệ.");
  const ticket = result.ticket;
  const summary = result.answer_text || ticket.summary || "Tôi đã xem yêu cầu.";
  body.querySelector(".message-text").textContent = summary;
  const meta = el("div", "ticket-meta");
  for (const value of [ticket.type, ticket.priority, ticket.route])
    meta.append(el("span", "", value));
  if (result.answer?.citations?.length) {
    const cites = result.answer.citations.map((c) => {
      const ref = `${c.path}:L${c.start_line}-L${c.end_line}`;
      return c.symbol ? `${ref} (${c.symbol})` : ref;
    });
    addList(body, "Trích dẫn đã kiểm chứng", cites);
  }
  if (result.questions?.length) {
    const list = el("ol", "questions");
    result.questions.forEach((q) => list.append(el("li", "", q)));
    body.append(list);
  }
  const details = el("details", "ticket-details");
  details.append(el("summary", "", "Phiếu issue"));
  details.append(meta);
  details.append(
    el("h3", "", "Mức độ ưu tiên"),
    el("p", "", ticket.priority_reason),
  );
  addList(details, "File liên quan", ticket.affected_files);
  addList(details, "Bước tái hiện", ticket.reproduction_steps, true);
  addList(details, "Tiêu chí chấp nhận", ticket.acceptance_criteria);
  addList(details, "Thông tin còn thiếu", ticket.missing_info);
  addList(details, "Cảnh báo", ticket.warnings);
  body.append(details);
  if (fix) {
    const message = el("p", "fix-hint", fix === true ? "Đang kiểm tra lượt UC3…" : statusLabel(fix.status));
    const check = actionButton("Xem kết quả UC3", () => recoverFix(result.run_id, check, message));
    body.append(message, check);
    if (fix === true && state.chat.lastFix === result.run_id) {
      queueMicrotask(() => { if (check.isConnected) check.click(); });
    }
  }
  const task = state.chat.tasks?.find((item) => item.id === result.run_id && item.workflow === "feature");
  if (task) body.append(taskStatusLine(task, "UC4 đã chạy. Bấm Xem tiến độ để xem kết quả."),
    actionButton("Xem tiến độ", () => recoverTask(task)));
  if (!fix && !task && !result.handoff_dismissed && (result.bugfix_offered || result.feature_offered)) {
    const actions = el("div", "task-actions");
    const runPrimary = el(
      "button",
      "fix-start",
      result.bugfix_offered ? "Chạy UC3 (Sửa lỗi)" : "Chạy UC4 (Triển khai)",
    );
    runPrimary.type = "button";
    runPrimary.addEventListener("click", async () => {
      if (state.busy) return;
      actions.remove();
      if (result.bugfix_offered) {
        await startFix(result.run_id);
      } else {
        const featureTask = { id: result.run_id, workflow: "feature" };
        rememberTask(featureTask);
        body.append(taskStatusLine(featureTask, "UC4 · Đang thực thi…"),
          actionButton("Xem tiến độ", () => recoverTask(featureTask)));
        await runTask(featureTask, "/api/features", { triage_run_id: result.run_id });
      }
    });
    const skip = actionButton("Bỏ qua", () => {
      const turn = state.chat?.turns?.find((item) => item.result?.run_id === result.run_id);
      if (turn?.result) turn.result.handoff_dismissed = true;
      result.handoff_dismissed = true;
      actions.remove();
      saveProjects();
    });
    actions.append(runPrimary, skip);
    body.append(actions);
  }
  $("message").placeholder =
    result.status === "ask_user"
      ? "Trả lời câu hỏi bổ sung…"
      : issuePlaceholder;
  $("trace-status").textContent = "Hoàn tất";
  $("trace-status").className = "";
  const totals = result.totals;
  $("run-info").textContent =
    `${result.run_id} · ${totals.llm_calls} model calls · ${totals.tool_calls} tool calls`;
  $("run-info").hidden = false;
}
async function send(event) {
  event.preventDefault();
  if (state.busy || !state.ready || !state.chat) return;
  const text = $("message").value.trim();
  if (!text) {
    $("notice").textContent = "Hãy nhập nội dung tin nhắn.";
    return;
  }
  const history = buildChatHistory(state.chat.turns, text.length + 30);
  const sentSet = new Set((state.chat.sentContextFiles || []).map((k) => String(k).toLowerCase()));
  const pendingFiles = state.chat.pendingContextFiles || [];
  const filesToSend = [];
  const skippedDuplicates = [];
  for (const item of pendingFiles) {
    const key = (item.key || item.name || "").toLowerCase();
    if (!key || sentSet.has(key) || filesToSend.some((entry) => entry.key === key)) {
      skippedDuplicates.push(item.name);
      continue;
    }
    filesToSend.push({ ...item, key });
  }
  const displayMessage = filesToSend.length
    ? `${text}\n\n[Đính kèm ngữ cảnh: ${filesToSend.map((f) => f.name).join(", ")}]`
    : text;
  const user = bubble("user", displayMessage);
  state.pendingMessage = text;
  $("message").value = "";
  $("notice").textContent = skippedDuplicates.length
    ? `Đã bỏ qua tệp trùng trong đoạn chat này: ${skippedDuplicates.join(", ")}.`
    : "";
  const answer = bubble("assistant", "Đang phân tích yêu cầu…", "pending");
  busy(true);
  const keepExecution = state.chat.lastFix || state.chat.lastTask;
  try {
    const response = await postJSON("/api/chat", {
      message: text,
      history,
      project_path: state.project.path,
      context_files: filesToSend.map(({ name, markdown }) => ({ name, markdown })),
      working_set_files: workingSetFilesForChat(state.chat).map((item) => item.path),
    });
    setRunControl(response);
    let started = false;
    const result = await consumeWorkflowStream(response, {
      onTrace(event) {
        if (!started && !keepExecution) {
          started = true;
          state.trace = [];
          state.traces.set(state.chat.id, state.trace);
          $("trace-list").replaceChildren();
          const control = state.runControl;
          resetFixView();
          state.runControl = control;
          syncSendButton();
          $("run-info").hidden = true;
          $("trace-status").textContent = "Đang phân tích yêu cầu";
          $("trace-status").className = "running";
        }
        trace(event);
      },
    });
    if (result.status === "stopped") {
      answer.querySelector(".message-text").textContent = result.message;
      $("trace-status").textContent = "Đã dừng";
      $("trace-status").className = "";
      state.chat.turns.push({ message: text, result: { reply: result.message } });
      saveProjects();
      return;
    }
    if (result.ticket && keepExecution) resetFixView();
    renderResult(result, answer);
    const { message, ...triage } = result;
    user.querySelector(".message-text").textContent = filesToSend.length
      ? `${message}\n\n[Đính kèm ngữ cảnh: ${filesToSend.map((f) => f.name).join(", ")}]`
      : message;
    if (filesToSend.length) {
      const sent = state.chat.sentContextFiles ??= [];
      for (const file of filesToSend) {
        if (!sent.includes(file.key)) sent.push(file.key);
      }
      state.chat.pendingContextFiles = [];
      renderContextAttachments();
    }
    state.chat.turns.push({ message, result: triage });
    if (!result.reply) {
      state.chat.lastFix = null;
      state.chat.lastTask = null;
    } else if (!keepExecution) {
      $("trace-status").textContent = "Hoàn tất";
      $("trace-status").className = "";
    }
    renderProjects();
    saveProjects();
  } catch (error) {
    answer.querySelector(".message-text").textContent =
      error instanceof TypeError
        ? "Không kết nối được máy chủ. Hãy thử lại."
        : error.message;
    answer.closest(".message").classList.add("error");
    $("message").value = text;
    $("trace-status").textContent = "Có lỗi";
    $("trace-status").className = "error";
  } finally {
    clearRunControl();
    state.pendingMessage = "";
    renderContextMeter();
    answer.closest(".message").classList.remove("pending");
    busy(false);
    scrollChat();
    $("message").focus();
  }
}
$("chat-form").addEventListener("submit", send);
$("message").addEventListener("input", renderContextMeter);
$("open-context").addEventListener("click", () => {
  renderContextInspector();
  $("context-dialog").showModal();
});
$("message").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!$("send").disabled) $("chat-form").requestSubmit();
  }
});
function saveProjects() {
  const notice = $("storage-notice");
  try {
    const serializable = state.projects.map((project) => ({
      ...project,
      chats: (project.chats || []).map(({ pendingContextFiles, ...rest }) => rest),
    }));
    localStorage.setItem(storageKey, JSON.stringify({
      projects: serializable, activeProject: state.project?.path,
    }));
    notice.hidden = true;
    return true;
  } catch {
    notice.textContent = "Không lưu được danh sách dự án và chat trong trình duyệt.";
    notice.hidden = false;
    return false;
  }
}
function renderProjects() {
  const list = $("project-list");
  list.replaceChildren();
  for (const project of state.projects) {
    const group = el("div", "project-group");
    const projectRow = el("div", "project-row");
    const button = el("button", "project-link");
    button.type = "button";
    button.disabled = state.busy;
    button.title = project.path;
    const icon = el("span", "folder-icon");
    icon.setAttribute("aria-hidden", "true");
    button.append(icon, el("span", "project-name", project.name));
    if (project === state.project) button.setAttribute("aria-current", "true");
    button.addEventListener("click", () => {
      selectProject(project);
      list.querySelector(".project-link[aria-current]")?.focus();
    });
    const removeProject = el("button", "project-delete", "×");
    removeProject.type = "button";
    removeProject.disabled = state.busy;
    removeProject.title = "Xóa dự án khỏi danh sách";
    removeProject.setAttribute("aria-label", `Xóa dự án “${project.name}”`);
    removeProject.addEventListener("click", () => deleteProject(project));
    projectRow.append(button, removeProject);
    group.append(projectRow);
    const chats = el("ul", "project-chats");
    chats.setAttribute("aria-label", "Chat của " + project.name);
    for (const chat of project.chats) {
      const title = chat.turns[0]?.message.split("\n")[0].slice(0, 72) || chat.tasks?.[0]?.module || "Chat mới";
      const row = el("li", "chat-row");
      const item = el("button", "chat-link", title);
      item.type = "button";
      item.disabled = state.busy;
      item.id = "chat-" + chat.id;
      item.title = title;
      if (chat === state.chat) item.setAttribute("aria-current", "true");
      item.addEventListener("click", () => {
        selectProject(project, chat);
        list.querySelector(".chat-link[aria-current]")?.focus();
      });
      const remove = el("button", "chat-delete", "×");
      remove.type = "button";
      remove.disabled = state.busy;
      remove.title = "Xóa chat";
      remove.setAttribute("aria-label", `Xóa chat “${title}”`);
      remove.addEventListener("click", () => deleteChat(project, chat));
      row.append(item, remove);
      chats.append(row);
    }
    if (!project.chats.length) chats.append(el("li", "project-empty", "Chưa có cuộc chat"));
    group.append(chats);
    list.append(group);
  }
}
function showProjects(visible) {
  $("projects-panel").classList.toggle("is-visible", visible);
  $("toggle-projects").setAttribute("aria-expanded", String(visible));
  if (visible) $("project-list").querySelector("[aria-current]")?.scrollIntoView({ block: "nearest" });
}
$("toggle-projects").addEventListener("click", () => showProjects(
  !$("projects-panel").classList.contains("is-visible"),
));
function deleteProject(project) {
  if (state.busy) return;
  const previous = state.projects;
  const index = previous.indexOf(project);
  if (index === -1) return;
  if (!window.confirm(`Xóa dự án “${project.name}” khỏi danh sách? (Thư mục trên máy không bị xóa)`)) return;
  const previousProject = state.project;
  state.projects = previous.filter((entry) => entry !== project);
  const next = state.projects[index] || state.projects[index - 1] || null;
  if (previousProject === project) state.project = next;
  if (!saveProjects()) {
    state.projects = previous;
    state.project = previousProject;
    return;
  }

  for (const chat of project.chats || []) {
    state.traces.delete(chat.id);
    for (const task of chat.tasks || []) {
      if (task.id) state.taskResults.delete(task.id);
    }
  }
  state.projectFiles.delete(project.path);
  state.projectFileSizes.delete(project.path);

  if (previousProject === project) selectProject(next);
  else renderProjects();

  const focus = next
    ? $("project-list").querySelector(".project-link[aria-current]")
    : $("open-project");
  focus?.focus();
}
function deleteChat(project, chat) {
  if (state.busy) return;
  const previous = project.chats;
  const index = previous.indexOf(chat);
  if (index === -1) return;
  const previousActive = project.activeChat;
  project.chats = previous.filter((entry) => entry !== chat);
  const next = project.chats[index] || project.chats[index - 1];
  if (previousActive === chat.id) project.activeChat = next?.id ?? null;
  if (!saveProjects()) {
    project.chats = previous;
    project.activeChat = previousActive;
    return;
  }

  state.traces.delete(chat.id);
  if (chat === state.chat) selectProject(project, next);
  else renderProjects();
  const focusChat = next || (project === state.project ? state.chat : null);
  const focus = focusChat ? $("chat-" + focusChat.id) : $("new-chat");
  focus?.focus();
}
function addEmptyChat(project) {
  const chat = { id: crypto.randomUUID(), turns: [], lastFix: null, sentContextFiles: [], readContextFiles: [] };
  project.chats.unshift(chat);
  return chat;
}
function selectProject(project, chat = null) {
  if (state.busy) return;
  state.project = project;
  state.chat = chat || project?.chats.find((entry) => entry.id === project.activeChat)
    || project?.chats[0] || null;
  if (project && !state.chat) state.chat = addEmptyChat(project);
  if (project) project.activeChat = state.chat.id;
  $("repository").textContent = project?.name || "Chưa mở dự án";
  $("repository").title = project?.path || "";
  if (project) loadProjectContext(project);
  renderProjects();
  renderChat();
  busy(false);
  if (project) saveProjects();
}
function renderChat() {
  const savedTrace = state.traces.get(state.chat?.id) || [];
  state.trace = [];
  $("messages").replaceChildren();
  $("trace-list").replaceChildren(
    el("li", "trace-empty", "Chưa có hoạt động."),
  );
  $("run-info").hidden = true;
  $("trace-status").textContent = "Chưa chạy";
  $("trace-status").className = "";
  $("message").value = "";
  $("message").placeholder = issuePlaceholder;
  $("notice").textContent = state.project ? state.configNotice : "";
  renderContextAttachments();
  resetFixView();
  if (!hasWork(state.chat)) {
    const empty = el("div", "empty-chat");
    empty.id = "empty-chat";
    const icon = el("span", "empty-icon", "⌘");
    icon.setAttribute("aria-hidden", "true");
    empty.append(icon, el("p", "", state.chat
      ? "Bạn đang gặp vấn đề gì với code?"
      : "Mở thư mục dự án để bắt đầu."));
    $("messages").append(empty);
  }
  for (const turn of state.chat?.turns || []) {
    bubble("user", turn.message);
    renderResult(turn.result, bubble("assistant"), turn.fix);
  }
  for (const task of state.chat?.tasks || []) {
    if (task.workflow !== "unit-tests") continue;
    const body = bubble("assistant", task.module);
    body.querySelector(".message-name").textContent = "UC7";
    body.append(actionButton("Xem kết quả UC7", () => recoverTask(task)));
  }
  const lastFix = state.chat?.turns.find((turn) => turn.result.run_id === state.chat.lastFix)?.fix;
  if (lastFix && lastFix !== true) state.fixRunId = lastFix.run_id;
  for (const entry of savedTrace) trace(entry);
  if (state.chat) state.traces.set(state.chat.id, state.trace);
  if (lastFix && lastFix !== true) renderFixResult(lastFix);
  const lastTask = state.chat?.tasks?.find((task) => task.id === state.chat.lastTask);
  if (lastTask) recoverTask(lastTask);
}
function hasWork(chat) {
  return Boolean(chat?.turns.length || chat?.tasks?.length);
}
$("new-chat").addEventListener("click", () => {
  if (state.busy || !state.project) return;
  if (hasWork(state.chat)) {
    const chat = state.project.chats.find((entry) => !hasWork(entry))
      || addEmptyChat(state.project);
    selectProject(state.project, chat);
  }
  $("message").focus();
});
async function requestFolder(endpoint, path) {
  const response = await requireOK(await fetch("/api/" + endpoint, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(path ? { path } : {}),
  }));
  return response.status === 204 ? null : response.json();
}
function folderBusy(value) {
  $("folder-up").disabled = value || !state.folder?.parent;
  $("folder-home").disabled = value || !state.folder?.home || state.folder.path === state.folder.home;
  $("folder-native").disabled = value;
  $("choose-folder").disabled = value || !state.folder;
  $("folder-list").querySelectorAll("button").forEach((button) => {
    button.disabled = value;
  });
}
function isCurrentFolderRequest(id) {
  return id === state.folderRequest && $("folder-picker").open;
}
async function browseFolder(path, retryFromDefault = false) {
  const id = ++state.folderRequest;
  const list = $("folder-list");
  state.folder = null;
  const location = $("folder-location");
  location.textContent = location.title = path || "";
  list.replaceChildren();
  folderBusy(true);
  $("folder-status").textContent = "Đang đọc thư mục…";
  try {
    const folderView = await requestFolder("project-folders", path);
    if (!isCurrentFolderRequest(id)) return;
    state.folder = folderView;
    location.textContent = location.title = folderView.path;
    for (const folder of state.folder.folders) {
      const row = el("li");
      const button = el("button", "", folder.name);
      button.type = "button";
      const icon = el("span", "folder-icon");
      icon.setAttribute("aria-hidden", "true");
      button.prepend(icon);
      button.addEventListener("click", () => browseFolder(folder.path));
      row.append(button);
      list.append(row);
    }
    $("folder-status").textContent = state.folder.folders.length ? "" : "Thư mục này không có thư mục con.";
  } catch (error) {
    if (!isCurrentFolderRequest(id)) return;
    if (retryFromDefault && path && error.status === 400) return browseFolder();
    $("folder-status").textContent = error.message;
  } finally {
    if (isCurrentFolderRequest(id)) folderBusy(false);
  }
}
function openPickedProject(picked) {
  let project = state.projects.find((entry) => entry.path === picked.path);
  if (!project) {
    project = { ...picked, chats: [] };
    state.projects.unshift(project);
  }
  loadProjectContext(project, true);
  selectProject(project);
  $("project-list").querySelector(".project-link[aria-current]")?.scrollIntoView({ block: "nearest" });
  showProjects(false);
  $("message").focus();
}
const folderPicker = $("folder-picker");
const folderDrag = $("folder-drag");
const folderPositionKey = "harness.folderPosition";
let folderDragOffset = null;
let folderPosition = null;
try {
  const saved = JSON.parse(sessionStorage.getItem(folderPositionKey));
  if (Number.isFinite(saved?.left) && Number.isFinite(saved?.top)) folderPosition = saved;
} catch {
  // The picker remains usable when browser storage is unavailable.
}
function positionFolder(left, top) {
  const viewport = document.documentElement;
  const clamp = (value, available) => Math.max(0, Math.min(value, available));
  folderPosition = {
    left: clamp(left, viewport.clientWidth - folderPicker.offsetWidth),
    top: clamp(top, viewport.clientHeight - folderPicker.offsetHeight),
  };
  folderPicker.style.left = folderPosition.left + "px";
  folderPicker.style.top = folderPosition.top + "px";
  folderPicker.classList.add("is-positioned");
}
folderDrag.addEventListener("pointerdown", (event) => {
  if (!event.isPrimary || event.button !== 0 || event.target.closest("button")) return;
  const rect = folderPicker.getBoundingClientRect();
  folderDragOffset = { id: event.pointerId, x: event.clientX - rect.left, y: event.clientY - rect.top };
  folderDrag.setPointerCapture(event.pointerId);
  event.preventDefault();
});
folderDrag.addEventListener("pointermove", (event) => {
  if (folderDragOffset?.id === event.pointerId)
    positionFolder(event.clientX - folderDragOffset.x, event.clientY - folderDragOffset.y);
});
folderDrag.addEventListener("lostpointercapture", () => {
  folderDragOffset = null;
  if (!folderPosition) return;
  try {
    sessionStorage.setItem(folderPositionKey, JSON.stringify(folderPosition));
  } catch {
    // The live position is kept even when the browser rejects storage writes.
  }
});
window.addEventListener("resize", () => {
  if (folderPicker.open && folderPosition) positionFolder(folderPosition.left, folderPosition.top);
});
$("open-project").addEventListener("click", () => {
  if (state.busy || folderPicker.open) return;
  folderPicker.showModal();
  if (folderPosition) positionFolder(folderPosition.left, folderPosition.top);
  browseFolder(state.folder?.path || state.project?.path, true);
});
$("folder-native").addEventListener("click", async () => {
  const id = ++state.folderRequest;
  folderBusy(true);
  $("folder-status").textContent = "Đang mở hộp chọn của hệ điều hành…";
  try {
    const picked = await requestFolder("projects/pick", state.folder?.path);
    if (!isCurrentFolderRequest(id)) return;
    if (picked) {
      state.folder = null;
      folderPicker.close();
      openPickedProject(picked);
    } else $("folder-status").textContent = "";
  } catch (error) {
    if (isCurrentFolderRequest(id)) $("folder-status").textContent = error.message;
  } finally {
    if (isCurrentFolderRequest(id)) folderBusy(false);
  }
});
$("folder-up").addEventListener("click", () => browseFolder(state.folder.parent));
$("folder-home").addEventListener("click", () => browseFolder(state.folder.home));
$("choose-folder").addEventListener("click", async () => {
  const id = ++state.folderRequest;
  folderBusy(true);
  try {
    const picked = await requestFolder("projects", state.folder.path);
    if (!isCurrentFolderRequest(id)) return;
    $("folder-picker").close();
    openPickedProject(picked);
  } catch (error) {
    if (isCurrentFolderRequest(id)) $("folder-status").textContent = error.message;
  } finally {
    if (isCurrentFolderRequest(id)) folderBusy(false);
  }
});
async function init() {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey));
    const projects = saved?.projects || [];
    if (!Array.isArray(projects) || projects.some((project) => !Array.isArray(project?.chats))) {
      throw new Error("Invalid project list");
    }
    state.projects = projects;
    selectProject(state.projects.find((project) => project.path === saved?.activeProject)
      || state.projects[0] || null);
  } catch {
    const notice = $("storage-notice");
    notice.textContent = "Không đọc được các dự án đã lưu trong trình duyệt.";
    notice.hidden = false;
  }
  try {
    const response = await fetch("/api/config");
    if (!response.ok) throw new Error();
    const config = await response.json();
    state.ready = config.ready;
    state.limits = config.bugfix_limits;
    state.contextBase = config.context_base || null;
    renderContextMeter();
    const providerName = { openai: "OpenAI", openrouter: "OpenRouter" }[config.provider] || "LLM";
    state.provider = providerName;
    $("model").textContent = config.model
      ? `${providerName} · ${config.model}`
      : providerName;
    const prefix = config.provider === "openrouter" ? "OPENROUTER" : "OPENAI";
    state.configNotice = state.ready
      ? ""
      : config.provider === "invalid"
        ? "LLM_PROVIDER phải là openai hoặc openrouter trong .env."
        : `Cần cấu hình ${prefix}_API_KEY và ${prefix}_MODEL.`;
    busy(state.busy);
  } catch {
    state.configNotice =
      "Không kết nối được máy chủ. Tải lại trang để thử lại.";
  }
  if (state.project) $("notice").textContent = state.configNotice;
}
const fixNodes = {
  "bugfix.prepare": "UC3 · Baseline toàn suite",
  "bugfix.reproduce": "UC3 · Tái hiện lỗi",
  "bugfix.localize": "UC3 · Định vị và lập kế hoạch",
  "bugfix.diagnose": "UC3 · Định vị và lập kế hoạch",
  "bugfix.plan": "UC3 · Lập kế hoạch",
  "bugfix.patch": "UC3 · Áp dụng diff",
  "bugfix.test": "UC3 · Kiểm thử",
  "bugfix.rollback": "UC3 · Hoàn tác bản sửa thất bại",
};
const fixEvents = {
  "bugfix.permission": "Quyết định cho phép chạy UC3",
  "bugfix.baseline": "Baseline trước sửa",
  "bugfix.reproduction_evidence": "Bằng chứng tái hiện lỗi",
  "bugfix.reproduction_needed": "Cần tái hiện thêm triệu chứng",
  "bugfix.test_recovery": "Tạo lại tệp test tái hiện",
  "bugfix.test_recovery_skipped": "Tiếp tục tạo test bằng công cụ thông thường",
  "bugfix.test_archive_saved": "Đã lưu test tái hiện",
  "bugfix.observation": "Quan sát",
  "bugfix.reasoning": "Giả thuyết và kế hoạch",
  "bugfix.patch_recovery": "Tạo lại bản vá từ dòng đã chẩn đoán",
  "bugfix.patch_recovery_skipped": "Tiếp tục sửa bằng công cụ thông thường",
  "bugfix.action": "Hành động sửa",
  "bugfix.test_result": "Kết quả test",
  "bugfix.rollback": "Hoàn tác",
  "bugfix.token_budget": "Đạt mốc token sau vòng sửa",
};
const executionTabs = ["trace", "results", "context"];
function selectExecutionTab(name) {
  for (const key of executionTabs) {
    $(key + "-tab").setAttribute("aria-selected", String(key === name));
    $(key + "-pane").hidden = key !== name;
  }
}
function resetFixView() {
  renderContextMeter();
  clearApprovalDock();
  $("fix-progress").hidden = true;
  $("fix-budget").textContent = "";
  $("results-pane").replaceChildren(el("p", "result-empty", "Chọn một tác vụ để xem kết quả và yêu cầu duyệt."));
  clearRunControl();
  state.fixRunId = null;
  state.selectedTask = null;
  selectExecutionTab("trace");
}
for (const key of executionTabs) {
  $(key + "-tab").addEventListener("click", () => selectExecutionTab(key));
  $(key + "-tab").addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const index = executionTabs.indexOf(key);
    const next = event.key === "Home"
      ? executionTabs[0]
      : event.key === "End"
        ? executionTabs[executionTabs.length - 1]
        : executionTabs[(index + (event.key === "ArrowRight" ? 1 : -1) + executionTabs.length) % executionTabs.length];
    selectExecutionTab(next);
    $(next + "-tab").focus();
  });
}
function updateFixProgress(event) {
  if (event.kind === "node.start" && fixNodes[event.name]) $("fix-stage").textContent = fixNodes[event.name];
  if (event.kind === "llm.request" || event.kind === "llm.call") {
    const node = state.trace.findLast((item) => item.run_id === state.fixRunId && item.kind === "node.start");
    const stage = fixNodes[node?.name] || "UC3";
    const retry = event.attempt > 1 ? ` (lần ${event.attempt})` : "";
    $("fix-stage").textContent = event.kind === "llm.request" ? `${stage} · Chờ ${state.provider}${retry}` : stage;
  }
  if (event.kind === "llm.timeout") $("fix-stage").textContent = `UC3 · Hết thời gian chờ ${state.provider}`;
  if (event.kind === "run.end") $("fix-stage").textContent = "UC3 · " + statusLabel(event.status);
  updateFixBudget(Date.parse(event.ts));
}
function updateFixBudget(now = Date.now()) {
  if (!state.fixRunId) return;
  const events = state.trace.filter((item) => item.run_id === state.fixRunId);
  const iteration = events.reduce((total, item) => Math.max(total, item.iteration || 0), 0);
  const start = events.find((item) => item.kind === "run.start");
  const end = events.find((item) => item.kind === "run.end");
  const seconds = start ? Math.max(0, Math.round(((end ? Date.parse(end.ts) : now) - Date.parse(start.ts)) / 1000)) : 0;
  const limits = state.limits;
  $("fix-budget").textContent = "Vòng " + iteration + "/" + (limits?.max_iterations ?? "—")
    + " · " + seconds + "/" + (limits?.timeout_seconds ?? "—") + " giây";
}
function statusLabel(status) {
  return { success: "Sửa thành công", stopped: "Dừng có kiểm soát", error: "Lỗi thực thi",
    awaiting_approval: "Chờ người dùng duyệt", awaiting_review_decision: "Cần quyết định review (Escalation)",
    declined: "Đã từ chối" }[status] || status;
}
async function requireOK(response) {
  if (response.ok) return response;
  const problem = await response.json().catch(() => ({}));
  const error = new Error(typeof problem.detail === "string" ? problem.detail
    : problem.detail?.[0]?.msg || "Máy chủ báo HTTP " + response.status + ".");
  error.status = response.status;
  throw error;
}
async function consumeWorkflowStream(response, { onTrace = trace, onActivity } = {}) {
  if (!response.body) throw new Error("Không nhận được luồng phản hồi.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "", result = null;
  try {
    while (true) {
      const { done, value } = await reader.read();
      onActivity?.();
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) >= 0) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        const lines = frame.split("\n");
        const kind = lines.find((line) => line.startsWith("event: "))?.slice(7);
        const data = lines.filter((line) => line.startsWith("data: ")).map((line) => line.slice(6)).join("\n");
        if (!data) continue;
        const payload = JSON.parse(data);
        if (kind === "trace") onTrace(payload);
        else if (kind === "result") result = payload;
        else if (kind === "error") throw new Error(payload.message);
      }
      if (result || done) break;
    }
  } finally {
    reader.releaseLock();
  }
  if (!result) throw new Error("Luồng kết thúc trước khi nhận được kết quả.");
  return result;
}
async function requestFix(path, payload, onAccepted) {
  const controller = new AbortController();
  let idle;
  function restartIdleLimit() {
    clearTimeout(idle);
    // SSE sends a keep-alive every 10 seconds even while a tool or model is busy.
    idle = setTimeout(() => controller.abort(), 30_000);
  }
  restartIdleLimit();
  try {
    const response = await postJSON(path, payload, controller.signal);
    setRunControl(response);
    onAccepted();
    restartIdleLimit();
    return await consumeWorkflowStream(response, {
      onActivity: restartIdleLimit,
      onTrace(event) {
        state.fixRunId = event.run_id;
        trace(event);
      },
    });
  } finally {
    clearRunControl();
    clearTimeout(idle);
    controller.abort();
  }
}
function download(name, content, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = el("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function actionButton(label, action) {
  const button = el("button", "result-action", label);
  button.type = "button";
  button.addEventListener("click", action);
  return button;
}
function testStatuses(report) {
  const statuses = new Map();
  for (const test of report?.tests || []) {
    if (!["failed", "error"].includes(statuses.get(test.node_id))) statuses.set(test.node_id, test.status);
  }
  return statuses;
}
function renderReport(parent, label, report) {
  const details = el("details", "result-details");
  details.append(el("summary", "", label));
  if (!report) details.append(el("p", "", "Chưa có báo cáo test."));
  else {
    details.append(el("p", "", report.passed + " pass · " + report.failed + " fail · " + report.skipped
      + " skip · " + report.error + " error · exit " + report.exit_code + " · " + report.duration + "s"));
    if (report.timed_out) details.append(el("p", "result-warning", "Test vượt thời gian cho phép."));
    if (report.error_message || report.cleanup_error) details.append(el("p", "result-warning", report.error_message || report.cleanup_error));
    const tests = el("ul", "test-list");
    for (const test of report.tests || []) {
      const item = el("li", "", test.status + " · " + test.node_id);
      if (test.message) item.append(el("pre", "", test.message));
      tests.append(item);
    }
    details.append(tests);
    if (report.stdout || report.stderr) details.append(el("pre", "", (report.stdout || "") + "\n" + (report.stderr || "")));
  }
  parent.append(details);
}
const _CACHE_DIFF_PATH = /(^|\/)(\.pytest_cache|__pycache__|\.mypy_cache|\.ruff_cache)\//;
function isIgnoredDiffPath(path) {
  return !path || _CACHE_DIFF_PATH.test(path);
}
function cleanPatchText(patch) {
  const out = [];
  let skip = false;
  for (const line of String(patch || "").split("\n")) {
    if (line.startsWith("diff --git ")) {
      const m = line.match(/^diff --git a\/(.+?) b\/(.+)$/);
      skip = Boolean(m && (isIgnoredDiffPath(m[1]) || isIgnoredDiffPath(m[2])));
    } else if (line.startsWith("--- ") && !skip) {
      const raw = line.slice(4).split("\t", 1)[0].replace(/^"|"$/g, "").replace(/^a\//, "");
      if (raw !== "/dev/null" && isIgnoredDiffPath(raw)) skip = true;
    }
    if (!skip) out.push(line);
  }
  return out.join("\n").trim();
}
function parseDiffFiles(patch) {
  const files = [];
  let current = null;
  let hunk = null;
  let oldLine = 0;
  let newLine = 0;
  let removed = [];
  let added = [];
  function flushChanges() {
    if (!hunk || (!removed.length && !added.length)) return;
    const count = Math.max(removed.length, added.length);
    for (let i = 0; i < count; i += 1) {
      const oldItem = removed[i] || null;
      const newItem = added[i] || null;
      hunk.rows.push({
        oldNum: oldItem ? oldItem.num : "",
        oldText: oldItem ? oldItem.text : "",
        oldKind: oldItem ? "diff-removed" : "diff-empty",
        newNum: newItem ? newItem.num : "",
        newText: newItem ? newItem.text : "",
        newKind: newItem ? "diff-added" : "diff-empty",
      });
    }
    removed = [];
    added = [];
  }
  const lines = String(patch || "").split("\n");
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    if (line.startsWith("diff --git ")) {
      flushChanges();
      const m = line.match(/^diff --git a\/(.+?) b\/(.+)$/);
      const path = m ? m[2] : line.slice(11);
      current = isIgnoredDiffPath(path) ? null : { path, additions: 0, deletions: 0, hunks: [] };
      if (current) files.push(current);
      hunk = null;
      continue;
    }
    if (line.startsWith("--- ")) {
      flushChanges();
      const next = lines[i + 1] || "";
      if (next.startsWith("+++ ")) {
        const oldP = line.slice(4).split("\t", 1)[0].replace(/^"|"$/g, "").replace(/^a\//, "");
        const newP = next.slice(4).split("\t", 1)[0].replace(/^"|"$/g, "").replace(/^b\//, "");
        const path = newP !== "/dev/null" ? newP : oldP;
        if (!current) {
          current = isIgnoredDiffPath(path) ? null : { path, additions: 0, deletions: 0, hunks: [] };
          if (current) files.push(current);
        } else if (path && !isIgnoredDiffPath(path)) {
          current.path = path;
        }
        hunk = null;
        i += 1;
      }
      continue;
    }
    if (!current) continue;
    const hMatch = line.match(/^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*)$/);
    if (hMatch) {
      flushChanges();
      oldLine = Number(hMatch[1]);
      newLine = Number(hMatch[2]);
      hunk = { header: line, rows: [] };
      current.hunks.push(hunk);
      continue;
    }
    if (!hunk) continue;
    if (line.startsWith("-")) {
      removed.push({ num: oldLine++, text: line.slice(1) });
      current.deletions += 1;
    } else if (line.startsWith("+")) {
      added.push({ num: newLine++, text: line.slice(1) });
      current.additions += 1;
    } else if (line.startsWith(" ")) {
      flushChanges();
      hunk.rows.push({
        oldNum: oldLine++,
        oldText: line.slice(1),
        oldKind: "",
        newNum: newLine++,
        newText: line.slice(1),
        newKind: "",
      });
    }
  }
  flushChanges();
  return files.filter((file) => file.hunks.length > 0 || file.additions > 0 || file.deletions > 0);
}
function patchSize(patch) {
  const files = parseDiffFiles(patch);
  return {
    files: files.length,
    additions: files.reduce((sum, f) => sum + f.additions, 0),
    deletions: files.reduce((sum, f) => sum + f.deletions, 0),
  };
}
function renderPatch(parent, { title, patch, note, archivePath, filename, open = false }) {
  const cleaned = cleanPatchText(patch);
  const diffFiles = parseDiffFiles(cleaned);
  const additions = diffFiles.reduce((sum, f) => sum + f.additions, 0);
  const deletions = diffFiles.reduce((sum, f) => sum + f.deletions, 0);
  const details = el("details", "result-details");
  details.open = open;
  details.append(el("summary", "", title + " · " + diffFiles.length + " tệp · +" + additions + " −" + deletions));
  details.append(el("p", "result-note", note));
  if (archivePath) details.append(el("p", "result-meta", "Kho test: " + archivePath));
  const container = el("div", "diff-files");
  for (const file of diffFiles) {
    const card = el("div", "diff-file");
    const header = el("div", "diff-file-header");
    header.append(
      el("span", "diff-file-path", file.path),
      el("span", "diff-file-stats", `+${file.additions} −${file.deletions}`),
    );
    const wrap = el("div", "diff-split-wrap");
    const table = el("table", "diff-split-table");
    const thead = el("thead");
    const headRow = el("tr");
    const oldTh = el("th", "diff-col-head diff-col-old", "Code cũ");
    oldTh.colSpan = 2;
    const newTh = el("th", "diff-col-head diff-col-new", "Code mới");
    newTh.colSpan = 2;
    headRow.append(oldTh, newTh);
    thead.append(headRow);
    const tbody = el("tbody");
    for (const hunk of file.hunks) {
      const hRow = el("tr", "diff-hunk-row");
      const hCell = el("td", "diff-hunk", hunk.header);
      hCell.colSpan = 4;
      hRow.append(hCell);
      tbody.append(hRow);
      for (const row of hunk.rows) {
        const tr = el("tr");
        tr.append(
          el("td", "diff-ln " + row.oldKind, String(row.oldNum)),
          el("td", "diff-code " + row.oldKind, row.oldText),
          el("td", "diff-ln " + row.newKind, String(row.newNum)),
          el("td", "diff-code " + row.newKind, row.newText),
        );
        tbody.append(tr);
      }
    }
    table.append(thead, tbody);
    wrap.append(table);
    card.append(header, wrap);
    container.append(card);
  }
  details.append(
    container,
    actionButton("Tải " + title.toLowerCase() + " (.patch)", () => download(filename, cleaned || patch, "text/x-diff")),
  );
  parent.append(details);
}
const fixBudgetLabels = {
  tokens: "Đã chạm ngân sách token.",
  time: "Đã hết thời gian sửa lỗi.",
  rounds: "Đã dùng hết số vòng sửa.",
  context: "Đã chạm giới hạn ngữ cảnh của model.",
  steps: "Đã dùng hết số bước của agent.",
  model_timeout: "Model phản hồi quá chậm.",
  test_timeout: "Bộ test đã hết thời gian chạy.",
};
function fixResultText(result) {
  return fixBudgetLabels[fixBudgetLimit(result)] || result.message || "";
}
function fixBudgetLimit(result) {
  if (result.failure_report) return result.failure_report.limit;
  if (result.status !== "stopped") return null;
  const reason = (result.message || "").replace(/^(BugfixBudgetExceeded|TokenBudgetExceeded): /, "").toLowerCase();
  if (/^(workflow token budget reached|stage token budget exhausted|token budget (insufficient|exceeded))/.test(reason)) return "tokens";
  if (reason.startsWith("workflow time budget exhausted")) return "time";
  if (reason === "maximum repair iterations reached") return "rounds";
  if (result.baseline?.timed_out || result.final_report?.timed_out) return "test_timeout";
  if (/^(đầu vào vượt giới hạn ngữ cảnh|estimated prompt exceeds the context input limit|llm request exceeded the model context window)/.test(reason)) return "context";
  if (reason.startsWith("llm timed out")) return "model_timeout";
  return null;
}
function renderFixFailure(parent, report) {
  const summary = el("div", "budget-report result-evidence");
  for (const [title, items, empty] of [
    ["Đã thử", report.tried, "Chưa có bước nào hoàn tất."],
    ["Giả thuyết bị loại", report.rejected_hypotheses, "Chưa loại được giả thuyết nào."],
    ["Bước tiếp theo", report.next_steps, "Xem chi tiết lượt chạy để tiếp tục."],
  ]) {
    const section = el("section");
    section.append(el("h4", "", items?.length > 3 ? `${title} (${items.length})` : title));
    if (!items?.length) {
      section.append(el("p", "", empty));
    } else {
      const list = el("ul");
      const visible = items.length > 3 ? [items[0], ...items.slice(-2)] : items;
      for (const item of visible) {
        const line = item.replace(/\s+/g, " ").trim();
        list.append(el("li", "", line.length > 165 ? line.slice(0, 162) + "…" : line));
      }
      section.append(list);
    }
    summary.append(section);
  }
  parent.append(summary);
}
function renderFixResult(result) {
  state.selectedTask = null;
  state.fixRunId = result.run_id;
  renderLoopCup();
  $("fix-progress").hidden = false;
  const pane = $("results-pane");
  pane.replaceChildren();
  const heading = el("h3", "result-verdict " + result.status, statusLabel(result.status));
  pane.append(heading, el("p", "result-message", fixResultText(result)));
  if (result.status === "declined") {
    clearApprovalDock();
    $("fix-progress").hidden = true;
    $("trace-status").textContent = "Đã từ chối";
    $("trace-status").className = "";
    selectExecutionTab("results");
    return;
  }
  const limit = fixBudgetLimit(result);
  const failure = result.failure_report || (limit && {
    tried: [
      ...(result.baseline ? ["Đã chạy bộ test trước khi sửa."] : []),
      ...(result.attempts || []).filter((attempt) => attempt.patch_summary || attempt.test_summary)
        .map((attempt) => `Vòng ${attempt.iteration}. ${attempt.patch_summary || "Đã chạy kiểm thử."}`),
    ],
    rejected_hypotheses: result.rejected_hypotheses,
    next_steps: ["Kiểm tra kết quả test gần nhất để chọn bước tiếp theo."],
  });
  const panel = failure ? el("details", "result-details") : pane;
  if (failure) {
    renderFixFailure(pane, failure);
    panel.append(el("summary", "", "Chi tiết lượt chạy"), el("p", "result-meta", result.message));
    addList(panel, "Đã thử", failure.tried);
    pane.append(panel);
  }
  renderApproval(panel, result, (decision) => reviewFix(result.triage_run_id, decision));
  renderChatApproval(result, (decision) => reviewFix(result.triage_run_id, decision), "UC3");
  renderFixReviewDecision(result);
  renderCodeReview(panel, result.review, result.status === "success");
  const totals = result.totals || {};
  panel.append(el("p", "result-meta", result.run_id + " · " + (result.attempts?.length || 0) + " vòng"
    + " · " + (result.duration_seconds ?? "—") + "s"
    + " · " + (totals.cost_usd == null ? "chưa có dữ liệu chi phí" : "$" + totals.cost_usd.toFixed(4))));
  if (Number.isFinite(totals.input_tokens) && Number.isFinite(totals.output_tokens)) {
    const used = totals.input_tokens + totals.output_tokens;
    const limit = result.limits?.max_tokens;
    panel.append(el("p", "result-meta", tokenNumber.format(used) + " token đã dùng"
      + (limit == null ? "" : " · Mốc dừng sau vòng " + tokenNumber.format(limit) + " token")));
  }
  const before = testStatuses(result.baseline), after = testStatuses(result.final_report);
  const originallyPassed = [...before].filter(([, value]) => value === "passed").map(([id]) => id);
  const regressions = originallyPassed.filter((id) => after.get(id) !== "passed");
  const evidence = el("section", "result-evidence");
  evidence.append(el("h4", "", "Bằng chứng kiểm thử"));
  evidence.append(el("p", "", result.final_report && result.baseline
    ? "Test vốn pass được giữ: " + (originallyPassed.length - regressions.length) + "/" + originallyPassed.length + "."
    : "Chưa đủ báo cáo trước/sau để kết luận regression."));
  const targets = result.target_tests || [];
  evidence.append(el("p", "", targets.length && result.final_report
    ? "Test mục tiêu pass: " + targets.filter((id) => after.get(id) === "passed").length + "/" + targets.length + "."
    : targets.length ? "Đã ghi nhận " + targets.length + " test mục tiêu từ bước tái hiện."
    : "Chưa có đủ bằng chứng test mục tiêu."));
  if (regressions.length && result.final_report) addList(evidence, "Test vốn pass nay fail/skip/mất khỏi suite", regressions);
  evidence.append(el("p", "result-note", "Đây là kiểm chứng lượt sửa, chưa phải kết quả chấm hidden tests. UC3 cần ≥10 bug, sửa đúng ≥40% và không regression."));
  panel.append(evidence);
  renderReport(panel, "Baseline · toàn bộ test trước sửa", result.baseline);
  renderReport(panel, "Toàn bộ test · lần thử cuối", result.final_report);
  const attempts = el("section", "attempts");
  attempts.append(el("h4", "", "Các vòng sửa"));
  for (const attempt of result.attempts || []) {
    const details = el("details", "result-details");
    details.append(el("summary", "", "Vòng " + attempt.iteration + " · " + (attempt.hypothesis || "Chưa có giả thuyết")));
    addList(details, "Kế hoạch", attempt.steps, true);
    if (attempt.patch_summary) details.append(el("p", "", attempt.patch_summary));
    if (attempt.test_summary) details.append(el("pre", "", attempt.test_summary));
    if (attempt.status === "unverified") details.append(el("p", "result-warning", "Chưa kiểm chứng" + (attempt.stop_reason ? ": " + attempt.stop_reason : "")));
    if (attempt.rejected_reason) details.append(el("p", "result-warning", "Bị loại: " + attempt.rejected_reason));
    attempts.append(details);
  }
  panel.append(attempts);
  if (result.status === "success") {
    const sourcePatch = result.diff || "";
    const testPatch = result.test_diff || "";
    const { files, additions, deletions } = patchSize(sourcePatch + "\n" + testPatch);
    if (files > 3 || additions + deletions > 100) panel.append(el("p", "result-warning", "Vượt 3 file hoặc 100 dòng: cần giải thích phạm vi sửa trong báo cáo."));
    if (sourcePatch) renderPatch(panel, {
      title: "Bản vá mã nguồn",
      patch: sourcePatch,
      note: result.attempts?.at(-1)?.patch_summary || "Thay đổi mã đã được kiểm chứng.",
      filename: result.run_id + "-source.patch",
      open: true,
    });
    if (testPatch) renderPatch(panel, {
      title: "Test tái hiện",
      patch: testPatch,
      note: "Test được thêm vào workspace để tái hiện lỗi và kiểm tra lại sau khi sửa.",
      archivePath: result.test_archive_path,
      filename: result.run_id + "-tests.patch",
    });
    const repro = result.reproduction_tests || {};
    if (repro.agent_written?.length || repro.repo_existing?.length) {
      const sources = el("details", "result-details");
      sources.append(el("summary", "", "Nguồn test tái hiện"));
      addList(sources, "Test do agent viết", repro.agent_written || [], true);
      addList(sources, "Test có sẵn của repo", repro.repo_existing || [], true);
      panel.append(sources);
    }
    if (!files) panel.append(el("p", "result-note", "Không có thay đổi để xuất bản vá."));
  } else panel.append(el("p", "result-note", "Không bàn giao bản vá khi lượt sửa chưa thành công. Xem các lần đã thử và trace."));
  addList(panel, "Giả thuyết bị loại", failure?.rejected_hypotheses ?? result.rejected_hypotheses);
  addList(panel, "Bước tiếp theo", failure?.next_steps ?? result.next_steps, true);
  if (result.workspace_path) panel.append(el("p", "result-meta", "Workspace: " + result.workspace_path));
  pane.append(actionButton("Tải báo cáo JSON", () => download(result.run_id + ".json", JSON.stringify(result, null, 2), "application/json")));
  const events = state.trace.filter((event) => event.run_id === result.run_id);
  if (events.length) pane.append(actionButton("Tải trace UC3 JSONL", () => download(result.run_id + ".jsonl",
    events.map((event) => JSON.stringify(event)).join("\n") + "\n", "application/x-ndjson")));
  $("fix-stage").textContent = "UC3 · " + statusLabel(result.status);
  $("trace-status").textContent = statusLabel(result.status);
  $("trace-status").className = result.status === "success" ? "" : "error";
  $("run-info").textContent = result.run_id + " · UC1: " + result.triage_run_id;
  $("run-info").hidden = false;
  selectExecutionTab("results");
}
function saveFix(triageId, fix) {
  const turn = state.chat.turns.find((entry) => entry.result.run_id === triageId);
  turn.fix = fix;
  state.chat.lastFix = fix ? triageId : null;
  if (fix) state.chat.lastTask = null;
  saveProjects();
  renderContextMeter();
}
async function recoverFix(triageId, button, message) {
  if (state.busy || button.disabled) return;
  const chat = state.chat;
  button.disabled = true;
  let following = chat.lastFix === triageId;
  let wait = false;
  let control;
  const isCurrent = () => state.chat === chat && button.isConnected && (!following || chat.lastFix === triageId);
  const clock = setInterval(() => {
    if (following && isCurrent()) updateFixBudget();
  }, 1000);
  try {
    const url = "/api/bugfix/" + encodeURIComponent(triageId);
    while (true) {
      if (wait) await new Promise((resolve) => setTimeout(resolve, control?.stopping ? 250 : 5000));
      wait = true;
      if (!isCurrent()) return;
      if (state.busy) continue;
      const response = await requireOK(await fetch(url, { signal: AbortSignal.timeout(15_000) }));
      const record = await response.json();
      if (!isCurrent()) return;
      if (state.busy) continue;
      if (record.state === "ready") {
        saveFix(triageId, null);
        message.textContent = "Chưa nhận được lượt sửa. Bạn có thể gửi lại yêu cầu sửa lỗi.";
        $("trace-status").textContent = "Chưa chạy UC3";
        $("trace-status").className = "";
        $("fix-progress").hidden = true;
        button.remove();
        return;
      }
      if (state.fixRunId !== record.run_id) $("fix-stage").textContent = "UC3 · Chuẩn bị workspace";
      state.fixRunId = record.run_id;
      $("fix-progress").hidden = false;
      const seen = new Set(state.trace.filter((event) => event.run_id === record.run_id).map((event) => event.seq));
      for (const event of record.trace || []) if (!seen.has(event.seq)) trace(event);
      if (record.result) {
        saveFix(triageId, record.result);
        renderFixResult(record.result);
        message.textContent = statusLabel(record.result.status) + ". " + fixResultText(record.result);
        button.remove();
        return;
      }
      if (record.state === "running" && record.run_id && (!control || state.runControl !== control)) {
        const stopPath = "/api/runs/" + encodeURIComponent(record.run_id) + "/stop";
        control = state.runControl = { stopPath, stopping: false };
        syncSendButton();
      }
      $("trace-status").textContent = control?.stopping ? "Đang dừng…" : "Đang sửa bug";
      $("trace-status").className = "running";
      message.textContent = "UC3 vẫn đang chạy. Đang tự động theo dõi kết quả…";
      if (!following) saveFix(triageId, true);
      following = true;
    }
  } catch (error) {
    if (isCurrent()) {
      message.textContent = error.message;
      if (!state.busy) {
        $("trace-status").textContent = "Chưa rõ kết quả UC3";
        $("trace-status").className = "error";
      }
    }
  } finally {
    if (control && state.runControl === control) clearRunControl();
    clearInterval(clock);
    button.disabled = false;
  }
}
async function startFix(triageId) {
  if (state.busy) return;
  busy(true);
  state.selectedTask = null;
  state.fixRunId = null;
  $("fix-progress").hidden = false;
  $("fix-stage").textContent = "UC3 · Chuẩn bị workspace";
  $("fix-budget").textContent = "";
  $("trace-status").textContent = "Đang sửa bug";
  $("trace-status").className = "running";
  $("results-pane").replaceChildren(el("p", "result-empty", "UC3 đang chạy. Mở Trace để theo dõi từng bước."));
  selectExecutionTab("trace");
  const body = bubble("assistant", "Đang sửa bug trên workspace riêng…", "pending");
  body.querySelector(".message-name").textContent = "UC3";
  const message = body.querySelector(".message-text");
  let accepted = false;
  let check;
  const clock = setInterval(updateFixBudget, 1000);
  try {
    const result = await requestFix("/api/bugfix", { triage_run_id: triageId, decision: "approve" }, () => {
      accepted = true;
      saveFix(triageId, true);
    });
    saveFix(triageId, result);
    renderFixResult(result);
    message.textContent = statusLabel(result.status) + ". " + fixResultText(result);
  } catch (error) {
    // A dropped stream is not a failed workflow; inspect the same run instead of retrying POST.
    if (accepted || !error.status || error.status === 409) {
      if (!accepted) saveFix(triageId, true);
      message.textContent = "Đang kết nối lại với lượt UC3…";
      check = actionButton("Kiểm tra kết quả UC3", () => recoverFix(triageId, check, message));
      body.append(check);
      $("trace-status").textContent = "Chưa rõ kết quả";
    } else {
      message.textContent = error.message;
      $("trace-status").textContent = "Chưa chạy UC3";
      $("fix-progress").hidden = true;
    }
    $("trace-status").className = "error";
  } finally {
    clearInterval(clock);
    body.closest(".message").classList.remove("pending");
    busy(false);
    scrollChat();
  }
  if (check) await recoverFix(triageId, check, message);
}

const approvalEvents = {
  requested: "Yêu cầu duyệt",
  review: "Đã nhận quyết định duyệt",
  approved: "Đã duyệt",
  rejected: "Đã từ chối",
  edited_and_approved: "Đã sửa rồi duyệt",
  decision: "Quyết định duyệt",
  execution_claimed: "Bắt đầu thực thi",
  executed: "Đã thực thi",
  blocked: "Đã chặn",
};
const taskEvents = {
  "feature.run.start": "UC4 · Đang lập kế hoạch",
  "feature.agent_budget": "UC4 · Ngân sách vòng agent",
  "feature.resume": "UC4 · Đã tải checkpoint",
  "feature.plan.ready": "UC4 · Đã lưu kế hoạch",
  "feature.step.started": "UC4 · Đang thực hiện bước",
  "feature.step.retry": "UC4 · Tự sửa lỗi sau khi test thất bại",
  "feature.regression.retry": "UC4 · Tự sửa lỗi kiểm tra hồi quy",
  "feature.step.done": "UC4 · Đã hoàn thành bước",
  "feature.command.start": "UC4 · Chạy lệnh trong Docker sandbox",
  "feature.command.done": "UC4 · Đã chạy xong lệnh",
  "feature.command.rollback": "UC4 · Hoàn tác workspace về mốc Git",
  "feature.checkpoint": "UC4 · Đã lưu checkpoint",
  "feature.tests": "UC4 · Kiểm thử",
  "feature.paused": "UC4 · Đã tạm dừng",
  "feature.stopped": "UC4 · Đã dừng",
  "feature.output_limit_retry": "UC4 · Tăng giới hạn đầu ra để thử lại",
  "unit_tests.progress": "UC7 · Sinh và kiểm chứng test",
  "unit_tests.checked": "UC7 · Đã đo coverage",
  "unit_tests.quality": "UC7 · Đã kiểm tra assertion",
};
const stepLabels = { todo: "Chưa làm", doing: "Đang làm", done: "Hoàn tất", failed: "Thất bại" };
function updateLivePlan(event) {
  if (event.kind === "feature.plan.ready") {
    const plan = el("ol", "task-steps");
    plan.id = "live-plan";
    for (const step of event.steps) {
      const item = el("li", step.status);
      item.append(el("strong", "", step.name), el("span", "step-status", stepLabels[step.status]));
      plan.append(item);
    }
    $("results-pane").replaceChildren(el("h3", "", "Kế hoạch · UC4"), plan);
  } else if (["feature.step.started", "feature.step.done"].includes(event.kind)) {
    const row = $("live-plan")?.children[event.step_index];
    if (!row) return;
    row.className = event.kind.endsWith(".done") ? "done" : "doing";
    row.querySelector(".step-status").textContent = stepLabels[row.className];
  }
}
function workflowLabel(workflow) {
  return {
    triage: "UC1",
    uc02_answer: "UC2",
    bugfix: "UC3",
    feature: "UC4",
    "unit-tests": "UC7",
    log_triage: "UC8",
  }[workflow] || "UC1";
}
function taskStatus(status) {
  return {
    success: "Hoàn tất", stopped: "Đã dừng", error: "Lỗi thực thi",
    awaiting_approval: "Chờ duyệt · UC5", awaiting_review_decision: "Cần quyết định review · UC6",
    product_bug: "Phát hiện lỗi sản phẩm", running: "Đang chạy",
  }[status] || status;
}
function reviewQuestions(result) {
  if (result?.status !== "awaiting_review_decision") return [];
  return [...new Set((result.review?.report?.findings || [])
    .map((finding) => (finding.user_question || "").trim()).filter(Boolean))];
}
function renderReviewQuestion(parent, result) {
  // Phần giải thích vẫn ở ô kết quả; việc chọn nằm ở thanh duyệt (approval dock) như UC5.
  if (!reviewQuestions(result).length) return;
  parent.append(el("p", "result-note",
    "Reviewer gặp mâu thuẫn giữa yêu cầu và AGENTS.md. Chọn cách xử lý ở thanh duyệt phía dưới khung chat."));
}
function renderReviewQuestionDock(result, task, workflow) {
  const dock = $("approval-dock");
  const questions = reviewQuestions(result);
  if (!dock || !questions.length) return;
  const answer = (choice, note = "") =>
    runTask(task, taskEndpoint(task) + "/review-decision", { choice, note });
  dock.dataset.approvalId = "review-" + (task.id || "");
  dock.replaceChildren();
  const card = el("div", "chat-approval-card");
  const head = el("div", "chat-approval-head");
  const titleWrap = el("div", "chat-approval-title");
  titleWrap.append(
    el("span", "chat-approval-icon", "?"),
    el("strong", "chat-approval-question", "Agent cần bạn quyết định"),
    el("span", "chat-approval-badge", `${workflow} · UC6`),
  );
  head.append(titleWrap, el("span", "chat-approval-risk risk-medium", "Mâu thuẫn yêu cầu"));
  card.append(head);
  for (const question of questions) card.append(el("p", "chat-approval-reason", question));

  const options = el("div", "chat-approval-options");
  const keep = el("button", "chat-approval-option chat-approval-approve review-action");
  keep.type = "button";
  keep.disabled = state.busy;
  keep.append(el("span", "chat-approval-num", "1"), el("span", "chat-approval-label", "Giữ theo yêu cầu của tôi"));
  keep.addEventListener("click", () => answer("keep_request"));

  const follow = el("form", "chat-approval-option chat-approval-reject-row");
  follow.append(el("span", "chat-approval-num", "2"), el("span", "chat-approval-no", "Sửa theo review"));
  const input = el("input", "chat-approval-input");
  input.type = "text";
  input.maxLength = 500;
  input.disabled = state.busy;
  input.placeholder = "Ghi chú thêm cho agent (không bắt buộc)…";
  input.setAttribute("aria-label", "Sửa theo review / AGENTS.md, kèm ghi chú");
  const send = el("button", "chat-approval-submit review-action", "Sửa");
  send.type = "submit";
  send.disabled = state.busy;
  follow.append(input, send);
  follow.addEventListener("click", (event) => {
    if (event.target !== send && !input.disabled) input.focus();
  });
  follow.addEventListener("submit", (event) => {
    event.preventDefault();
    if (!state.busy) answer("follow_review", input.value.trim());
  });
  options.append(keep, follow);
  card.append(options);
  dock.append(card);
  dock.hidden = false;
  scrollChat();
}
function renderCodeReview(parent, review, accepted = false) {
  if (!review) return;
  const escalated = Boolean(review.escalated || review.status === "awaiting_review_decision");
  const report = review.report;
  const section = el("section", "result-evidence code-review-section" + (escalated ? " is-escalated" : ""));
  section.append(el("h4", "", "Code Review · UC6"));
  if (escalated && accepted) {
    section.append(el("p", "result-note",
      "Reviewer chưa approve sau 2 vòng sửa; bạn đã chọn nhận bản vá. Finding bên dưới giữ để tham khảo."));
  } else if (escalated) {
    section.append(el("p", "result-warning review-escalation-badge",
      "Chưa approve · Escalation: " + (review.message || "Cần người dùng quyết định về các finding còn lại.")));
  } else if (review.status === "in_review") {
    section.append(el("p", "result-note", "Đang trong quá trình review / sửa bổ sung (chưa escalation)."));
  } else if (review.status === "error") {
    section.append(el("p", "result-warning", "Lỗi code review: " + (review.message || "Không thể xác minh review.")));
  }
  if (report) {
    const verdict = report.verdict === "approve" && !escalated ? "approve" : "request_changes";
    const verdictLabel = verdict === "approve" ? "Verdict: Approve" : "Verdict: Request changes";
    section.append(el("p", "review-verdict-badge " + verdict, verdictLabel));
    if (report.summary) section.append(el("p", "", report.summary));
    const findings = report.findings || [];
    if (findings.length) {
      const list = el("ul", "review-findings");
      for (const finding of findings) {
        const item = el("li", "review-finding severity-" + (finding.severity || "medium"));
        const loc = finding.file + ":" + finding.line + (finding.end_line ? "-" + finding.end_line : "");
        const header = el("div", "review-finding-header");
        header.append(
          el("span", "review-severity severity-" + (finding.severity || "medium"), (finding.severity || "").toUpperCase()),
          el("span", "review-rule", finding.rule || ""),
          el("code", "review-location", loc),
        );
        item.append(header);
        if (finding.message) item.append(el("p", "review-finding-message", finding.message));
        if (finding.suggestion) item.append(el("p", "review-suggestion", "Gợi ý sửa: " + finding.suggestion));
        if (finding.user_question) item.append(el("p", "result-warning", "Cần bạn quyết định: " + finding.user_question));
        list.append(item);
      }
      section.append(list);
    } else {
      section.append(el("p", "result-note", "Không có finding nào."));
    }
  }
  parent.append(section);
}
function postJSON(path, payload, signal) {
  return fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  }).then(requireOK);
}
function formatApprovalPreview(args) {
  if (typeof args?.patch === "string" && args.patch.trim()) return cleanPatchText(args.patch) || args.patch;
  if (typeof args?.command === "string" && args.command.trim()) {
    const cwd = args.cwd && args.cwd !== "." ? `(${args.cwd}) ` : "";
    return `${cwd}$ ${args.command}`;
  }
  if (typeof args?.cmd === "string" && args.cmd.trim()) return `$ ${args.cmd}`;
  return JSON.stringify(args || {}, null, 2);
}
function clearApprovalDock() {
  const dock = $("approval-dock");
  if (!dock) return;
  dock.hidden = true;
  dock.replaceChildren();
  delete dock.dataset.approvalId;
}
function renderChatApproval(result, submit, workflow = "UC5") {
  const dock = $("approval-dock");
  if (!dock) return;
  const approval = result?.approval;
  const pending = Boolean(approval?.request_id && result.status === "awaiting_approval" && approval.status === "pending");
  if (!pending) {
    clearApprovalDock();
    return;
  }
  const risk = { low: "Thấp", medium: "Trung bình", high: "Cao", critical: "Nghiêm trọng" };
  const args = approval.arguments || {};
  dock.dataset.approvalId = approval.request_id;
  dock.replaceChildren();

  const card = el("div", "chat-approval-card");
  const head = el("div", "chat-approval-head");
  const titleWrap = el("div", "chat-approval-title");
  titleWrap.append(
    el("span", "chat-approval-icon", "⌘"),
    el("strong", "chat-approval-question", `Cho phép thực hiện ${approval.tool_name}?`),
    el("span", "chat-approval-badge", `${workflow} · UC5`),
  );
  head.append(
    titleWrap,
    el("span", `chat-approval-risk risk-${approval.risk_level || "high"}`, "Rủi ro " + (risk[approval.risk_level] || approval.risk_level)),
  );
  card.append(head);
  if (approval.reason) card.append(el("p", "chat-approval-reason", approval.reason));
  if (args.explanation) card.append(el("p", "chat-approval-reason", args.explanation));
  card.append(el("pre", "chat-approval-content", formatApprovalPreview(args)));

  const options = el("div", "chat-approval-options");

  // Option 1: Approve this time
  const approveRow = el("button", "chat-approval-option chat-approval-approve review-action");
  approveRow.type = "button";
  approveRow.disabled = state.busy;
  approveRow.append(
    el("span", "chat-approval-num", "1"),
    el("span", "chat-approval-label", "Chấp nhận (chỉ lần này)"),
  );
  approveRow.addEventListener("click", () => {
    submit({ request_id: approval.request_id, decision: "approve", reason: "", instruction: "" });
  });

  // Option 2: No + guidance input for the agent to read
  const rejectForm = el("form", "chat-approval-option chat-approval-reject-row");
  rejectForm.append(
    el("span", "chat-approval-num", "2"),
    el("span", "chat-approval-no", "No"),
  );
  const input = el("input", "chat-approval-input");
  input.type = "text";
  input.maxLength = 2000;
  input.disabled = state.busy;
  input.placeholder = "Nhập yêu cầu để agent làm cách khác…";
  input.setAttribute("aria-label", "Từ chối và nhập yêu cầu cho agent");
  const sendReject = el("button", "chat-approval-submit review-action", "Từ chối");
  sendReject.type = "submit";
  sendReject.disabled = state.busy;
  rejectForm.append(input, sendReject);
  rejectForm.addEventListener("click", (event) => {
    if (event.target !== sendReject && !input.disabled) input.focus();
  });
  rejectForm.addEventListener("submit", (event) => {
    event.preventDefault();
    if (state.busy) return;
    const text = input.value.trim();
    submit({
      request_id: approval.request_id,
      decision: "reject",
      reason: text,
      instruction: text,
    });
  });

  options.append(approveRow, rejectForm);
  card.append(options);
  dock.append(card);
  dock.hidden = false;
  scrollChat();
}
function renderApproval(panel, result, submit) {
  const approval = result.approval;
  if (!approval && !result.audit?.length) return;
  const pending = Boolean(approval && result.status === "awaiting_approval" && approval.status === "pending");
  if (!result.audit?.length && pending) return;
  const section = el("section", "approval-panel");
  section.append(el("h4", "", "Nhật ký phê duyệt · UC5"));
  if (approval && !pending) {
    section.append(el("p", "result-meta", `${approval.tool_name} · ${approvalEvents[approval.status] || approval.status}`));
  }
  if (result.audit?.length) {
    const audit = el("details", "result-details");
    audit.append(el("summary", "", "Xem nhật ký phê duyệt"));
    const rows = el("ol", "task-log");
    for (const entry of result.audit) {
      const when = new Date(entry.timestamp).toLocaleString("vi-VN");
      rows.append(el("li", "", [when, approvalEvents[entry.action] || entry.action,
        entry.reviewer, entry.decision].filter(Boolean).join(" · ")));
    }
    audit.append(rows);
    section.append(audit);
  }
  panel.append(section);
}
function renderFixReviewDecision(result) {
  // UC6 hết 2 vòng sửa: người quyết định nhận hay bỏ bản vá đã qua toàn bộ test.
  if (result.status !== "awaiting_review_decision" || !result.triage_run_id) return;
  const dock = $("approval-dock");
  if (!dock) return;
  const decide = (choice) => reviewFix(result.triage_run_id, { choice }, "/review-decision");
  dock.dataset.approvalId = "fix-review-" + result.run_id;
  dock.replaceChildren();
  const card = el("div", "chat-approval-card");
  const head = el("div", "chat-approval-head");
  const titleWrap = el("div", "chat-approval-title");
  titleWrap.append(
    el("span", "chat-approval-icon", "?"),
    el("strong", "chat-approval-question", "Reviewer đã hết 2 vòng sửa. Bạn quyết định?"),
    el("span", "chat-approval-badge", "UC3 · UC6"),
  );
  head.append(titleWrap);
  card.append(head, el("p", "chat-approval-reason",
    "Bản vá đã qua toàn bộ test. Các finding còn lại của reviewer nằm ở tab Kết quả."));
  const options = el("div", "chat-approval-options");
  const accept = el("button", "chat-approval-option chat-approval-approve review-action");
  accept.type = "button";
  accept.disabled = state.busy;
  accept.append(el("span", "chat-approval-num", "1"), el("span", "chat-approval-label", "Nhận bản vá"));
  accept.addEventListener("click", () => decide("accept"));
  const reject = el("button", "chat-approval-option review-action");
  reject.type = "button";
  reject.disabled = state.busy;
  reject.append(el("span", "chat-approval-num", "2"), el("span", "chat-approval-label", "Không nhận"));
  reject.addEventListener("click", () => decide("reject"));
  options.append(accept, reject);
  card.append(options);
  dock.append(card);
  dock.hidden = false;
  scrollChat();
}
async function reviewFix(triageId, decision, path = "/review") {
  if (state.busy) return;
  busy(true);
  $("notice").textContent = "";
  const clock = setInterval(updateFixBudget, 1000);
  let reconnect;
  try {
    const result = await requestFix("/api/bugfix/" + encodeURIComponent(triageId) + path, decision,
      () => saveFix(triageId, true));
    saveFix(triageId, result);
    renderFixResult(result);
  } catch (error) {
    $("notice").textContent = error.message;
    const refresh = actionButton("Tải lại kết quả UC3", () => recover());
    const recover = () => recoverFix(triageId, refresh, $("notice"));
    if (!error.status || error.status === 409) reconnect = recover;
    $("results-pane").append(refresh);
  } finally {
    clearInterval(clock);
    busy(false);
  }
  if (reconnect) await reconnect();
}
function taskEndpoint(task) {
  return "/api/" + (task.workflow === "feature" ? "features" : "unit-tests")
    + (task.id ? "/" + encodeURIComponent(task.id) : "");
}
function rememberTask(task) {
  const tasks = state.chat.tasks ??= [];
  if (!tasks.some(({ id }) => id === task.id)) tasks.push(task);
  state.chat.lastTask = task.id;
  state.chat.lastFix = null;
  renderProjects();
  saveProjects();
  renderContextMeter();
}
// Dòng trạng thái trong tin nhắn chat, để kết quả UC4/UC7 hiện cả ở chat chứ không chỉ ở khung bên phải.
function taskStatusLine(task, text) {
  const line = el("p", "fix-hint", text);
  line.dataset.task = task.id || "";
  return line;
}
// Trả lời trong chat bằng chính nội dung agent viết: mục tiêu + các bước của agent lập kế hoạch,
// nhận xét của agent reviewer. Harness chỉ thêm nhãn trạng thái và danh sách file lấy từ diff.
function renderTaskReply(line, result, statusText) {
  line.textContent = statusText;
  if (line.nextElementSibling?.classList.contains("task-reply")) line.nextElementSibling.remove();
  const plan = result.task;
  const review = result.review?.message;
  if (!plan && !review) {
    if (result.message) line.textContent += ": " + result.message;
    return;
  }
  const reply = el("div", "task-reply");
  if (plan?.objective) reply.append(el("p", "", plan.objective));
  if (plan?.steps?.length) {
    const steps = el("ol", "questions");
    plan.steps.forEach((s) => steps.append(el("li", "", (s.status === "done" ? "✓ " : "") + s.name)));
    reply.append(steps);
  }
  const files = [...(result.diff || "").matchAll(/^\+\+\+ b\/(.+)$/gm)].map((m) => m[1]);
  if (files.length) reply.append(el("p", "", "File đã sửa: " + files.join(", ")));
  if (review) reply.append(el("p", "", "Reviewer: " + review));
  else if (result.message && result.status !== "success") reply.append(el("p", "", result.message));
  line.after(reply);
}
function renderTaskResult(result, task) {
  if (task?.id && result) {
    state.taskResults.set(task.id, result);
    renderContextMeter();
  }
  const panel = $("results-pane");
  const uc = workflowLabel(task.workflow);
  const label = result.status === "success" && result.coverage?.meets_target === false
    ? "Test pass · Chưa đạt coverage" : taskStatus(result.status);
  for (const line of document.querySelectorAll("#messages .fix-hint[data-task]")) {
    if (task.id && line.dataset.task === task.id) renderTaskReply(line, result, uc + " · " + label);
  }
  panel.replaceChildren(
    el("h3", "result-verdict " + result.status, uc + " · " + label),
    el("p", "result-message", result.message || ""),
  );
  renderApproval(panel, result, (decision) => runTask(task, taskEndpoint(task) + "/review", decision));
  renderChatApproval(result, (decision) => runTask(task, taskEndpoint(task) + "/review", decision), uc);
  renderCodeReview(panel, result.review);
  if (task.workflow === "feature") {
    renderReviewQuestion(panel, result);
    renderReviewQuestionDock(result, task, uc);
  }
  if (task.workflow === "feature") {
    const plan = result.task;
    if (plan) {
      const details = el("section", "task-plan");
      details.append(el("h4", "", plan.title), el("p", "", plan.objective));
      const list = el("ol", "task-steps");
      for (const step of plan.steps) {
        const item = el("li", step.status);
        item.append(el("strong", "", step.name), el("span", "step-status", stepLabels[step.status] || step.status));
        if (step.description) item.append(el("p", "", step.description));
        list.append(item);
      }
      details.append(list);
      addList(details, "Ràng buộc", plan.constraints);
      addList(details, "Tiêu chí chấp nhận", plan.acceptance_criteria);
      if (plan.progress?.length) {
        const log = el("details", "result-details");
        log.append(el("summary", "", "Nhật ký checkpoint"));
        const rows = el("ol", "task-log");
        for (const step of plan.progress) rows.append(el("li", "", step.message));
        log.append(rows);
        details.append(log);
      }
      if (plan.context_summary) {
        const context = el("details", "result-details");
        const summary = plan.context_summary;
        context.append(el("summary", "", "Ngữ cảnh để tiếp tục"), el("p", "", summary.current_state));
        addList(context, "Các bước đã xong", summary.completed_steps);
        addList(context, "Rủi ro đang mở", summary.open_risks);
        context.append(el("p", "", summary.next_step));
        details.append(context);
      }
      panel.append(details);
      if (["stopped", "error"].includes(result.status) && !["rejected", "blocked"].includes(result.approval?.status))
        panel.append(actionButton(plan.steps.length ? "Tiếp tục từ checkpoint" : "Tiếp tục lập kế hoạch",
          () => runTask(task, taskEndpoint(task) + "/resume")));
    }
  } else if (result.coverage) {
    const { before, after, delta, meets_target, empty_baseline } = result.coverage;
    const pct = (value) => value === null ? "—" : value.toLocaleString("vi-VN", { maximumFractionDigits: 2 }) + "%";
    const coverage = el("section", "result-evidence");
    coverage.append(el("h4", "", result.module), el("p", "", "Coverage " + pct(before) + " → " + pct(after)));
    if (empty_baseline) coverage.append(el("p", "result-note", "Baseline 0% vì pytest chưa tìm thấy test."));
    if (delta !== null) {
      coverage.append(el("p", meets_target ? "" : "result-warning",
        (delta > 0 ? "+" : "") + delta.toLocaleString("vi-VN", { maximumFractionDigits: 2 })
        + " điểm phần trăm · " + (meets_target ? "Đạt" : "Chưa đạt") + " mốc tăng 20 điểm"));
    }
    if (result.quality) coverage.append(el("p", "", result.quality.passed + " test đạt kiểm tra assertion · " + result.quality.rejected + " bị loại"));
    panel.append(coverage);
    renderReport(panel, "Kết quả test trước khi sinh", result.baseline);
    renderReport(panel, "Kết quả test sau khi sinh", result.after);
    if (result.evidence) {
      const bug = el("section", "result-evidence");
      bug.append(el("h4", "", "Bằng chứng tái hiện lỗi"),
        el("p", "", result.evidence.contract),
        el("pre", "", result.evidence.test.node_id + "\n" + result.evidence.test.message));
      panel.append(bug);
    }
  }
  if (result.diff && ["success", "product_bug"].includes(result.status)) {
    renderPatch(panel, {
      title: task.workflow === "feature" ? "Diff tính năng" : "Diff unit test",
      patch: result.diff, filename: task.id + ".patch", open: true,
      note: result.status === "product_bug" ? "Test tái hiện lỗi vừa được xác nhận." : "Bản vá được tạo trong workspace.",
    });
  }
  if (result.workspace_path) panel.append(el("p", "result-meta", "Workspace " + result.workspace_path));
  if (result.trace_file) panel.append(el("p", "result-meta", "Trace " + result.trace_file));
  if (result.storage_error) panel.append(el("p", "result-warning", result.storage_error));
  if (result.status === "running") {
    panel.append(actionButton("Kiểm tra lại kết quả", () => recoverTask(task)));
    if (state.runControl?.task !== task)
      state.runControl = {
        task, stopping: false, stopPath: task.workflow === "feature" ? taskEndpoint(task) + "/stop"
          : "/api/runs/" + encodeURIComponent(task.id) + "/stop",
      };
  } else if (state.runControl?.task === task) state.runControl = null;
  syncSendButton();
  $("fix-progress").hidden = false;
  $("fix-stage").textContent = uc + " · " + label;
  $("fix-budget").textContent = result.run_id || "";
  $("trace-status").textContent = label;
  $("trace-status").className = result.status === "error" ? "error" : result.status === "running" ? "running" : "";
  selectExecutionTab("results");
}
async function recoverTask(task) {
  if (state.busy) return;
  const chat = state.chat;
  state.selectedTask = task;
  state.fixRunId = null;
  rememberTask(task);
  try {
    const response = await requireOK(await fetch(taskEndpoint(task)));
    const result = await response.json();
    if (state.chat === chat && state.selectedTask === task) renderTaskResult(result, task);
  } catch (error) {
    if (state.chat !== chat || state.selectedTask !== task) return;
    renderTaskResult({ status: "error", message: error.message }, task);
    if (error.status === 404 && task.workflow === "feature") {
      $("results-pane").append(actionButton("Thử lại", () => runTask(task, "/api/features", { triage_run_id: task.id })));
    }
  }
}
async function runTask(task, endpoint, payload = {}) {
  if (state.busy) return;
  state.selectedTask = task;
  state.fixRunId = null;
  const uc = workflowLabel(task.workflow);
  $("fix-progress").hidden = false;
  $("fix-stage").textContent = uc + " · Đang chuẩn bị";
  $("fix-budget").textContent = "";
  $("trace-status").textContent = "Đang thực thi";
  $("trace-status").className = "running";
  $("results-pane").replaceChildren(el("p", "result-empty", "Đang thực thi " + uc + "…"));
  selectExecutionTab("trace");
  busy(true);
  try {
    const response = await postJSON(endpoint, payload);
    if (!task.id) {
      task.id = response.headers.get("x-run-id");
      const body = bubble("assistant", task.module);
      body.querySelector(".message-name").textContent = "UC7";
      body.append(taskStatusLine(task, "UC7 · Đang thực thi…"),
        actionButton("Xem kết quả UC7", () => recoverTask(task)));
    }
    if (task.id) rememberTask(task);
    setRunControl(response, task);
    const result = await consumeWorkflowStream(response);
    renderTaskResult(result, task);
  } catch (error) {
    renderTaskResult({ status: "error", message: error.message }, task);
    if (task.id) $("results-pane").append(actionButton("Tải lại trạng thái", () => recoverTask(task)));
  } finally {
    clearRunControl();
    busy(false);
  }
}
$("send").addEventListener("click", async (event) => {
  const control = state.runControl;
  if (!control || control.stopping) return;
  event.preventDefault();
  control.stopping = true;
  syncSendButton();
  $("trace-status").textContent = "Đang dừng…";
  const { task } = control;
  try {
    await postJSON(control.stopPath, {});
    if (!state.busy && task) {
      while (state.runControl === control && state.selectedTask === task) {
        await recoverTask(task);
        if (state.runControl === control) await new Promise((resolve) => setTimeout(resolve, 250));
      }
    }
  } catch (error) {
    if (state.runControl === control) {
      $("notice").textContent = error.message;
      control.stopping = false;
      syncSendButton();
      if (!state.busy && task) await recoverTask(task);
    }
  }
});
$("open-unit-tests").addEventListener("click", () => {
  $("unit-test-form").reset();
  const errEl = $("test-module-error");
  if (errEl) {
    errEl.textContent = "";
    errEl.hidden = true;
  }
  $("unit-test-dialog").showModal();
});
$("pick-test-module").addEventListener("click", async () => {
  if (!state.project) return;
  const btn = $("pick-test-module");
  const errEl = $("test-module-error");
  btn.disabled = true;
  if (errEl) {
    errEl.textContent = "";
    errEl.hidden = true;
  }
  try {
    const resp = await fetch("/api/unit-tests/pick-module", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: state.project.path }),
    });
    if (resp.status === 204) return;
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      if (errEl) {
        errEl.textContent = data.detail || "Không chọn được tệp.";
        errEl.hidden = false;
      }
      return;
    }
    if (data.module) $("test-module").value = data.module;
  } catch {
    if (errEl) {
      errEl.textContent = "Không mở được hộp chọn tệp trên máy.";
      errEl.hidden = false;
    }
  } finally {
    btn.disabled = false;
  }
});
$("unit-test-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (state.busy || !state.project) return;
  const module = $("test-module").value.trim().replaceAll("\\", "/");
  if (!module) return;
  const expected_behavior = $("test-contract").value.trim();
  $("unit-test-dialog").close();
  runTask({ id: null, module, workflow: "unit-tests" }, "/api/unit-tests",
    { project_path: state.project.path, module, expected_behavior });
});
if ($("open-log-triage")) {
  $("open-log-triage").addEventListener("click", () => {
    $("log-triage-form").reset();
    $("log-triage-dialog").showModal();
  });
}
if ($("log-triage-form")) {
  $("log-triage-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (state.busy || !state.project) return;
    const log_text = $("log-triage-input").value.trim();
    if (!log_text) return;
    $("log-triage-dialog").close();
    $("fix-progress").hidden = false;
    $("fix-stage").textContent = "UC8 · Đang phân tích log lỗi";
    $("fix-budget").textContent = "";
    $("trace-status").textContent = "Đang thực thi";
    $("trace-status").className = "running";
    selectExecutionTab("trace");
    busy(true);
    try {
      const resp = await postJSON("/api/log-triage", { project_path: state.project.path, log_text });
      const res = await consumeWorkflowStream(resp);
      const r = res?.report;
      const lines = r ? [
        `Phân loại: ${r.category}`,
        `Nguyên nhân gốc: ${r.root_cause}`,
        `Chữ ký lỗi: ${r.error_signature}`,
        `Tệp liên quan: ${(r.affected_files || []).join(", ") || "(không có)"}`,
        `Đề xuất xử lý: ${r.recommended_action}`,
        ...(r.rerun_command ? [`Lệnh chạy lại kiểm soát: ${r.rerun_command}`] : []),
        ...((r.other_groups || []).map((g, i) =>
          `Nhóm lỗi khác ${i + 2} · ${g.category}: ${g.root_cause}` +
          ((g.affected_files || []).length ? ` (tệp: ${g.affected_files.join(", ")})` : ""))),
        ...(res.compressed ? [`Rút gọn log: ${res.compressed.original_lines} → ${res.compressed.kept_lines} dòng (${res.compressed.was_truncated ? "đã cắt gọn" : "giữ nguyên"})`] : []),
        ...((res.past_matches || []).length ? [`Khớp bộ nhớ lỗi cũ (${res.past_matches.length}): ` + res.past_matches.map((m) => `#${m.incident_id} [${m.category}] ${m.root_cause} (${m.match_reason})`).join(" | ")] : []),
      ] : [res?.message || res?.error || "Không có báo cáo UC8."];
      const body = bubble("assistant", lines.join("\n"));
      body.querySelector(".message-name").textContent = "UC8";
      if (r?.evidence_lines?.length) {
        const evidence = el("details", "result-details");
        evidence.append(el("summary", "", "Dòng lỗi agent dùng làm bằng chứng"),
          el("pre", "chat-approval-content", r.evidence_lines.join("\n")));
        body.append(evidence);
      }
      if (res?.compressed?.text) {
        const kept = el("details", "result-details");
        kept.append(
          el("summary", "", `Log đã rút gọn gửi cho model (${res.compressed.kept_lines} dòng · ${res.compressed.kept_chars} ký tự)`),
          el("pre", "chat-approval-content", res.compressed.text),
        );
        body.append(kept);
      }
      if (state.chat && r) {
        state.chat.turns.push({
          message: "[UC8 · Phân tích log lỗi]",
          result: { reply: lines.join("\n"), report: r, status: res?.status, run_id: res?.run_id },
        });
        saveProjects();
      }
      $("trace-status").textContent = res?.status === "success" ? "Hoàn tất" : "Lỗi";
      $("trace-status").className = res?.status === "success" ? "done" : "error";
    } catch (error) {
      const body = bubble("assistant", `Lỗi UC8: ${error.message}`);
      body.querySelector(".message-name").textContent = "UC8";
      $("trace-status").textContent = "Lỗi";
      $("trace-status").className = "error";
    } finally {
      $("fix-progress").hidden = true;
      busy(false);
    }
  });
}
function renderContextAttachments() {
  const box = $("context-attachments");
  const badge = $("context-sent-badge");
  if (!box) return;
  const pending = state.chat?.pendingContextFiles || [];
  const sent = state.chat?.sentContextFiles || [];
  box.replaceChildren();
  for (const item of pending) {
    const chip = el("span", "context-chip");
    chip.append(el("span", "context-chip-name", item.name));
    const remove = el("button", "context-chip-remove", "×");
    remove.type = "button";
    remove.title = `Gỡ tệp ${item.name}`;
    remove.setAttribute("aria-label", `Gỡ tệp ${item.name}`);
    remove.addEventListener("click", () => {
      if (!state.chat) return;
      state.chat.pendingContextFiles = (state.chat.pendingContextFiles || []).filter(
        (entry) => entry.key !== item.key,
      );
      renderContextAttachments();
      renderContextMeter();
    });
    chip.append(remove);
    box.append(chip);
  }
  box.hidden = !pending.length;
  if (badge) {
    if (sent.length) {
      badge.textContent = `Đã gắn: ${sent.length} tệp`;
      badge.title = `Các tệp đã gửi trong đoạn chat này (không gửi trùng): ${sent.join(", ")}`;
      badge.hidden = false;
    } else {
      badge.textContent = "";
      badge.hidden = true;
    }
  }
}
function addContextAttachment(item) {
  if (!state.chat) return false;
  const key = (item.key || item.name || "").toLowerCase();
  if (!key) return false;
  const sent = new Set((state.chat.sentContextFiles || []).map((k) => String(k).toLowerCase()));
  const pending = state.chat.pendingContextFiles ??= [];
  if (sent.has(key) || pending.some((entry) => entry.key === key)) {
    $("notice").textContent = `Tệp “${item.name}” đã được thêm trong đoạn chat này nên không gửi trùng lại.`;
    return false;
  }
  pending.push({ name: item.name, key, markdown: item.markdown, chars: item.chars });
  $("notice").textContent = item.truncated
    ? `Đã thêm “${item.name}” vào ngữ cảnh (nội dung dài đã được rút gọn).`
    : `Đã thêm “${item.name}” vào ngữ cảnh cho lượt gửi tiếp theo.`;
  renderContextAttachments();
  renderContextMeter();
  return true;
}
function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = String(reader.result || "");
      const comma = result.indexOf(",");
      resolve(comma >= 0 ? result.slice(comma + 1) : result);
    };
    reader.onerror = () => reject(new Error(`Không đọc được tệp ${file.name}.`));
    reader.readAsDataURL(file);
  });
}
function initContextAttachments() {
  const btn = $("add-context-btn");
  const fileInput = $("context-file-input");
  if (!btn || !fileInput) return;

  btn.addEventListener("click", () => {
    if (state.busy || !state.chat) return;
    fileInput.value = "";
    fileInput.click();
  });
  fileInput.addEventListener("change", async () => {
    const files = Array.from(fileInput.files || []);
    if (!files.length || !state.chat) return;
    for (const file of files) {
      const key = file.name.toLowerCase();
      const sent = new Set((state.chat.sentContextFiles || []).map((k) => String(k).toLowerCase()));
      const pending = state.chat.pendingContextFiles || [];
      if (sent.has(key) || pending.some((entry) => entry.key === key)) {
        $("notice").textContent = `Tệp “${file.name}” đã được thêm trong đoạn chat này nên không gửi trùng lại.`;
        continue;
      }
      try {
        const content_base64 = await fileToBase64(file);
        const response = await postJSON("/api/context/upload", { filename: file.name, content_base64 });
        const converted = await response.json();
        addContextAttachment(converted);
      } catch (error) {
        $("notice").textContent = error.message;
      }
    }
    fileInput.value = "";
  });
}
initContextAttachments();
const layoutStorageKey = "harness.layout.v1";
function initPanelResizers() {
  const main = document.querySelector("main");
  const leftHandle = $("resizer-left");
  const rightHandle = $("resizer-right");
  if (!main || !leftHandle || !rightHandle) return;
  const defaults = { left: 245, right: 420 };
  let widths = { ...defaults };
  try {
    const saved = JSON.parse(localStorage.getItem(layoutStorageKey));
    if (Number.isFinite(saved?.left)) widths.left = saved.left;
    if (Number.isFinite(saved?.right)) widths.right = saved.right;
  } catch {
    // Keep default widths if storage is unavailable.
  }
  const apply = (persist = false) => {
    const total = main.clientWidth || window.innerWidth;
    const minChat = 320;
    widths.left = Math.max(170, Math.min(widths.left, Math.max(170, total - widths.right - minChat - 84)));
    widths.right = Math.max(280, Math.min(widths.right, Math.max(280, total - widths.left - minChat - 84)));
    main.style.setProperty("--projects-w", `${Math.round(widths.left)}px`);
    main.style.setProperty("--trace-w", `${Math.round(widths.right)}px`);
    if (persist) {
      try {
        localStorage.setItem(layoutStorageKey, JSON.stringify(widths));
      } catch {
        // Ignore storage write failure.
      }
    }
  };
  apply(false);
  function bind(handle, side) {
    let drag = null;
    handle.addEventListener("pointerdown", (event) => {
      if (!event.isPrimary || event.button !== 0) return;
      drag = { id: event.pointerId, startX: event.clientX, startW: widths[side] };
      handle.classList.add("is-dragging");
      handle.setPointerCapture(event.pointerId);
      event.preventDefault();
    });
    handle.addEventListener("pointermove", (event) => {
      if (drag?.id !== event.pointerId) return;
      const delta = event.clientX - drag.startX;
      widths[side] = side === "left" ? drag.startW + delta : drag.startW - delta;
      apply(false);
    });
    handle.addEventListener("lostpointercapture", () => {
      if (!drag) return;
      drag = null;
      handle.classList.remove("is-dragging");
      apply(true);
    });
    handle.addEventListener("dblclick", () => {
      widths[side] = defaults[side];
      apply(true);
    });
    handle.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      event.preventDefault();
      const step = event.shiftKey ? 40 : 16;
      const dir = event.key === "ArrowRight" ? 1 : -1;
      widths[side] += side === "left" ? dir * step : -dir * step;
      apply(true);
    });
  }
  bind(leftHandle, "left");
  bind(rightHandle, "right");
  window.addEventListener("resize", () => apply(false));
}
initPanelResizers();
init();
