// Dashboard eval + Trace & Audit. Chỉ đọc API /api/evals, /api/traces, /api/audit.
// Mọi chuỗi từ dữ liệu đều gán bằng textContent (không dùng innerHTML) để tránh XSS.
(() => {
  const SVG = "http://www.w3.org/2000/svg";
  const node = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = text;
    return n;
  };
  const svgNode = (tag, attrs = {}) => {
    const n = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    return n;
  };
  const getJSON = async (url, options) => {
    const response = await fetch(url, options);
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    return response.json();
  };
  const pct = (v) => (v === null || v === undefined ? "—" : `${Math.round(v * 100)}%`);
  const num = (v, digits = 0) =>
    v === null || v === undefined ? "—" : Number(v).toLocaleString("vi-VN", { maximumFractionDigits: digits });
  const usd = (v) => (v === null || v === undefined ? "—" : `$${Number(v).toFixed(v < 0.01 ? 5 : 3)}`);
  const sec = (v) => (v === null || v === undefined ? "—" : `${num(v, 1)} s`);
  const when = (s) => String(s || "")
    .replace(/^(\d{4})(\d{2})(\d{2})[-T](\d{2})(\d{2}).*$/, "$1-$2-$3 $4:$5")
    .replace("T", " ").slice(0, 16);
  const badge = (status) => {
    const s = String(status || "").toUpperCase();
    return node("span", `badge ${s === "PASS" ? "ok" : s === "FAIL" ? "bad" : "warn"}`, s || "—");
  };
  const ucLabel = (r) => `${r.uc.toUpperCase()} · ${r.name}`;

  // ---------------- điều hướng ----------------
  const views = { dashboard: renderDashboard, traces: renderTraces };
  function show(view) {
    document.querySelectorAll(".side-link").forEach((b) => {
      if (b.dataset.view === view) b.setAttribute("aria-current", "page");
      else b.removeAttribute("aria-current");
    });
    const insights = document.getElementById("insights-view");
    const isChat = view === "chat";
    document.body.classList.toggle("view-insights", !isChat);
    insights.hidden = isChat;
    for (const [name] of Object.entries(views)) {
      document.getElementById(`${name}-view`).hidden = name !== view;
    }
    if (!isChat) views[view]();
    // Màn hình hẹp: thanh bên là lớp phủ, đóng lại sau khi chọn.
    if (document.getElementById("projects-panel").classList.contains("is-visible")) {
      document.getElementById("toggle-projects").click();
    }
  }
  document.querySelectorAll(".side-link").forEach((b) => b.addEventListener("click", () => show(b.dataset.view)));
  document.getElementById("new-chat")?.addEventListener("click", () => show("chat"));
  document.getElementById("project-list")?.addEventListener("click", () => show("chat"));

  // ---------------- biểu đồ cột ngang (SVG) ----------------
  function barChart(title, rows, value, format, max) {
    const box = node("div", "card card-pad chart");
    box.append(node("p", "chart-title", title));
    const data = rows.filter((r) => value(r) !== null && value(r) !== undefined);
    if (!data.length) {
      box.append(node("p", "empty-note", "Chưa có dữ liệu."));
      return box;
    }
    const top = max ?? Math.max(...data.map(value)) ?? 1;
    const rowH = 24;
    const width = 420;
    const labelW = 120;
    const svg = svgNode("svg", { viewBox: `0 0 ${width} ${data.length * rowH + 4}`, role: "img" });
    data.forEach((r, i) => {
      const y = i * rowH + 2;
      const w = top > 0 ? ((width - labelW - 70) * value(r)) / top : 0;
      const label = svgNode("text", { x: 0, y: y + 15 });
      label.textContent = `${r.uc.toUpperCase()}${r.variant === "baseline" ? " (cơ bản)" : ""}`;
      const track = svgNode("rect", { x: labelW, y: y + 5, width: width - labelW - 70, height: 12, rx: 3, fill: "#242424" });
      const bar = svgNode("rect", {
        x: labelW, y: y + 5, width: Math.max(2, w), height: 12, rx: 3,
        fill: r.variant === "baseline" ? "#7a7a7a" : r.mode === "live" ? "#5b6fd6" : "#3f4a7a",
      });
      const tip = svgNode("title");
      tip.textContent = `${ucLabel(r)} · ${r.mode} · ${format(value(r))}`;
      bar.append(tip);
      const text = svgNode("text", { x: width - 64, y: y + 15 });
      text.textContent = format(value(r));
      svg.append(label, track, bar, text);
    });
    box.append(svg);
    return box;
  }

  function table(headers, rows) {
    const t = node("table", "data-table");
    const head = node("tr");
    headers.forEach((h) => head.append(node("th", h.num ? "num" : "", h.label ?? h)));
    const thead = node("thead");
    thead.append(head);
    t.append(thead);
    const body = node("tbody");
    for (const cells of rows) {
      const tr = node("tr");
      cells.forEach((c, i) => {
        const td = node("td", headers[i].num ? "num" : "");
        if (c instanceof Node) td.append(c);
        else td.textContent = c ?? "—";
        tr.append(td);
      });
      body.append(tr);
    }
    t.append(body);
    const wrap = node("div", "card");
    wrap.append(t);
    return wrap;
  }

  // ---------------- Dashboard eval ----------------
  let evalData = null;
  async function renderDashboard() {
    const page = document.getElementById("dashboard-view");
    page.replaceChildren(node("h1", "", "Dashboard eval"),
      node("p", "insight-sub", "Đang đọc evals/reports/ …"));
    try {
      evalData = await getJSON("/api/evals");
    } catch (error) {
      const retry = node("button", "btn", "Thử lại");
      retry.type = "button";
      retry.addEventListener("click", renderDashboard);
      page.append(node("p", "empty-note", `Không đọc được báo cáo: ${error.message}`), retry);
      return;
    }
    const { latest, history, regression, live_repeat: repeat } = evalData;
    page.replaceChildren(node("h1", "", "Dashboard eval"),
      node("p", "insight-sub", `Tổng hợp ${history.length} báo cáo trong evals/reports/. Chạy thêm: python -m evals.run --all (offline) hoặc python -m evals.live_repeat (live).`));

    const live = latest.filter((r) => r.mode === "live" && r.variant === "full");
    const best = new Map();
    for (const r of latest.filter((x) => x.variant === "full")) {
      if (!best.has(r.uc) || r.mode === "live") best.set(r.uc, r);
    }
    const kpi = (label, value) => {
      const k = node("div", "kpi");
      k.append(node("span", "", label), node("strong", "", value));
      return k;
    };
    const rows = [...best.values()];
    const meanPass = rows.length ? rows.reduce((s, r) => s + r.pass_rate, 0) / rows.length : null;
    const liveCost = live.filter((r) => r.avg_cost_usd !== null);
    const kpis = node("div", "kpis");
    kpis.append(
      kpi("UC có báo cáo", String(rows.length)),
      kpi("Tỉ lệ pass trung bình", pct(meanPass)),
      kpi("UC đã chạy live", String(live.length)),
      kpi("Chi phí live TB / case", liveCost.length ? usd(liveCost.reduce((s, r) => s + r.avg_cost_usd, 0) / liveCost.length) : "—"),
    );
    page.append(kpis);

    page.append(node("h2", "", "Theo UC (lần chạy mới nhất; ưu tiên live)"));
    const charts = node("div", "grid-3");
    const sorted = rows.sort((a, b) => a.uc.localeCompare(b.uc));
    charts.append(
      barChart("Tỉ lệ pass", sorted, (r) => r.pass_rate, pct, 1),
      barChart("Chi phí trung bình / case (USD)", sorted.filter((r) => r.mode === "live"), (r) => r.avg_cost_usd, usd),
      barChart("Độ trễ trung bình / case", sorted.filter((r) => r.mode === "live"), (r) => r.avg_latency_s, sec),
    );
    page.append(charts);

    page.append(node("h2", "", "Báo cáo mới nhất"));
    page.append(table(
      ["UC", "Bản", "Chế độ", "Trạng thái", { label: "Pass", num: 1 }, { label: "Token / case", num: 1 },
        { label: "Chi phí / case", num: 1 }, { label: "Độ trễ / case", num: 1 }, "Thời điểm"],
      latest.map((r) => [ucLabel(r), r.variant === "baseline" ? "cơ bản" : "hiện tại", r.mode, badge(r.status),
        `${r.passed}/${r.total} (${pct(r.pass_rate)})`, num(r.avg_tokens),
        r.avg_cost_usd === null ? "—" : `${usd(r.avg_cost_usd)}${r.cost_estimated ? " *" : ""}`,
        sec(r.avg_latency_s), when(r.generated_at)]),
    ));
    page.append(node("p", "insight-sub", "* Chi phí ước tính theo bảng giá trong evals/pricing.yaml khi API không trả cost. Báo cáo offline dùng FakeLLM nên token/chi phí không phản ánh model thật."));

    page.append(compareSection(history));
    if (regression) page.append(regressionSection(regression));
    if (repeat) page.append(repeatSection(repeat));
  }

  function compareSection(history) {
    const wrap = node("section");
    wrap.append(node("h2", "", "So sánh hai lần chạy"));
    const bar = node("div", "toolbar");
    const ucSelect = node("select");
    const ucs = [...new Set(history.map((r) => r.uc))].sort();
    ucs.forEach((uc) => ucSelect.append(new Option(uc.toUpperCase(), uc)));
    const pickA = node("select");
    const pickB = node("select");
    bar.append(node("span", "badge", "UC"), ucSelect, node("span", "badge", "A"), pickA, node("span", "badge", "B"), pickB);
    const out = node("div");
    wrap.append(bar, out);
    const label = (r) => `${when(r.generated_at)} · ${r.mode}${r.variant === "baseline" ? " · cơ bản" : ""} · ${r.passed}/${r.total}`;
    const fill = () => {
      const runs = history.filter((r) => r.uc === ucSelect.value);
      for (const select of [pickA, pickB]) {
        select.replaceChildren(...runs.map((r, i) => new Option(label(r), String(i))));
      }
      const base = runs.findIndex((r) => r.variant === "baseline");
      pickA.value = String(base >= 0 ? base : Math.min(1, runs.length - 1));
      pickB.value = String(runs.findIndex((r) => r.variant !== "baseline" && r.mode === "live") >= 0
        ? runs.findIndex((r) => r.variant !== "baseline" && r.mode === "live") : 0);
      render();
    };
    const render = () => {
      const runs = history.filter((r) => r.uc === ucSelect.value);
      const a = runs[Number(pickA.value)];
      const b = runs[Number(pickB.value)];
      if (!a || !b) {
        out.replaceChildren(node("p", "empty-note", "Cần ít nhất một báo cáo."));
        return;
      }
      const line = (name, va, vb, fmt, higherBetter) => {
        const delta = node("span");
        if (va !== null && vb !== null && va !== undefined && vb !== undefined && va !== vb) {
          const better = higherBetter ? vb > va : vb < va;
          delta.className = better ? "delta-up" : "delta-down";
          delta.textContent = `${vb > va ? "▲" : "▼"} ${fmt(Math.abs(vb - va))}`;
        } else delta.textContent = "—";
        return [name, fmt(va), fmt(vb), delta];
      };
      out.replaceChildren(table(["Chỉ số", "A", "B", "Thay đổi (B so với A)"], [
        line("Tỉ lệ pass", a.pass_rate, b.pass_rate, pct, true),
        line("Token / case", a.avg_tokens, b.avg_tokens, num, false),
        line("Chi phí / case", a.avg_cost_usd, b.avg_cost_usd, usd, false),
        line("Độ trễ / case", a.avg_latency_s, b.avg_latency_s, sec, false),
      ]));
    };
    ucSelect.addEventListener("change", fill);
    pickA.addEventListener("change", render);
    pickB.addEventListener("change", render);
    ucSelect.value = ucs.includes("uc03") ? "uc03" : ucs[0];
    fill();
    return wrap;
  }

  function regressionSection(reg) {
    const wrap = node("section");
    wrap.append(node("h2", "", "Regression evaluation: agent cơ bản và agent hiện tại"),
      node("p", "insight-sub", `Nguồn: ${reg.path} · chi tiết và giải thích trong docs/regression_report.md`));
    for (const uc of ["uc03", "uc04"]) {
      if (!reg[uc]) continue;
      const rows = Object.entries(reg[uc].metrics).map(([k, m]) => {
        const fmt = (v) => (typeof v === "boolean" ? (v ? "có" : "không")
          : k.includes("rate") ? pct(v) : k.includes("cost") ? usd(v) : num(v, 2));
        return [k, fmt(m.baseline), fmt(m.full)];
      });
      wrap.append(node("p", "chart-title", uc.toUpperCase()), table(["Chỉ số", "Cơ bản", "Hiện tại"], rows));
    }
    return wrap;
  }

  function repeatSection(repeat) {
    const wrap = node("section");
    wrap.append(node("h2", "", `Dao động khi chạy live ${repeat.repeat} lần`),
      node("p", "insight-sub", "Mỗi ô: trung bình (thấp nhất – cao nhất, σ độ lệch chuẩn). Nguồn: evals/reports/live_repeat/."));
    const spread = (s, fmt) => (s.mean === null ? "—" : `${fmt(s.mean)} (${fmt(s.min)} – ${fmt(s.max)}, σ ${fmt(s.stdev)})`);
    wrap.append(table(["UC", "Tỉ lệ pass", "Token / case", "Chi phí / case", "Độ trễ / case"],
      Object.entries(repeat.ucs).map(([uc, s]) => [uc.toUpperCase(), spread(s.pass_rate, pct),
        spread(s.avg_tokens, num), spread(s.avg_cost_usd, usd), spread(s.avg_latency_s, sec)])));
    return wrap;
  }

  // ---------------- Trace & Audit ----------------
  let traceTab = "traces";
  async function renderTraces() {
    const page = document.getElementById("traces-view");
    const tabs = node("div", "tabs");
    for (const [id, label] of [["traces", "Lịch sử trace"], ["audit", "Audit log"]]) {
      const b = node("button", "", label);
      b.type = "button";
      b.setAttribute("aria-selected", String(traceTab === id));
      b.addEventListener("click", () => { traceTab = id; renderTraces(); });
      tabs.append(b);
    }
    const body = node("div");
    page.replaceChildren(node("h1", "", "Trace & Audit"),
      node("p", "insight-sub", "Mỗi lần chạy có run ID và một file trace JSONL; audit log ghi mọi lời gọi MCP và mọi quyết định duyệt."),
      tabs, body);
    if (traceTab === "traces") await traceBrowser(body);
    else await auditView(body);
  }

  async function traceBrowser(body) {
    let files = [];
    try {
      files = await getJSON("/api/traces");
    } catch (error) {
      body.append(node("p", "empty-note", error.message));
      return;
    }
    const bar = node("div", "toolbar");
    const source = node("select");
    [["", "Mọi nguồn"], ["web", "Web (phiên chat)"], ["eval", "Eval"], ["mcp", "MCP"], ["sample", "Trace mẫu"]]
      .forEach(([v, l]) => source.append(new Option(l, v)));
    const search = node("input");
    search.placeholder = "Lọc theo tên / run ID";
    bar.append(source, search, node("span", "badge", `${files.length} file`));
    const list = node("div", "card trace-files");
    const viewer = node("div", "card");
    viewer.append(node("p", "empty-note", "Chọn một trace bên trái."));
    const split = node("div", "split");
    split.append(list, viewer);
    body.append(bar, split);
    const draw = () => {
      const q = search.value.trim().toLowerCase();
      const shown = files.filter((f) => (!source.value || f.source === source.value) && (!q || f.path.toLowerCase().includes(q)));
      list.replaceChildren(...shown.slice(0, 250).map((f) => {
        const b = node("button", "trace-file");
        b.type = "button";
        b.append(node("strong", "", f.name), node("span", "", `${f.source} · ${when(f.modified)} · ${num(f.size / 1024, 1)} KB`));
        b.addEventListener("click", () => {
          list.querySelectorAll("[aria-current]").forEach((x) => x.removeAttribute("aria-current"));
          b.setAttribute("aria-current", "true");
          openTrace(f.path, viewer);
        });
        return b;
      }));
      if (!shown.length) list.append(node("p", "empty-note", "Không có trace khớp bộ lọc."));
    };
    source.addEventListener("change", draw);
    search.addEventListener("input", draw);
    draw();
  }

  async function openTrace(path, viewer) {
    viewer.replaceChildren(node("p", "empty-note", "Đang tải…"));
    let data;
    try {
      data = await getJSON(`/api/traces/view?path=${encodeURIComponent(path)}`);
    } catch (error) {
      viewer.replaceChildren(node("p", "empty-note", error.message));
      return;
    }
    const head = node("div", "card-pad");
    const kinds = Object.entries(data.kinds).sort((a, b) => b[1] - a[1]);
    const chips = node("div", "toolbar");
    kinds.slice(0, 12).forEach(([k, n]) => chips.append(node("span", "badge", `${k} × ${n}`)));
    const s = data.stats;
    head.append(node("p", "hash", path), node("p", "chart-title",
      `${data.events.length} event · ${num(s.input_tokens)} token vào · ${num(s.output_tokens)} token ra · ${sec(s.seconds)}${data.truncated ? " · (đã cắt)" : ""}`), chips);
    const events = node("div", "events");
    for (const e of data.events) {
      const row = node("div", "event");
      const kind = String(e.kind || "?");
      const { run_id: _r, seq, ts, kind: _k, ...rest } = e;
      row.append(node("span", "", `#${seq ?? ""}`),
        node("span", `kind k-${kind.split(".")[0]}`, kind),
        node("span", "body", `${String(ts || "").slice(11, 23)}  ${JSON.stringify(rest).slice(0, 600)}`));
      events.append(row);
    }
    viewer.replaceChildren(head, events);
  }

  async function auditView(body) {
    let data;
    try {
      data = await getJSON("/api/audit");
    } catch (error) {
      body.append(node("p", "empty-note", error.message));
      return;
    }
    const bar = node("div", "toolbar");
    const verify = node("button", "btn primary", "Kiểm tra chuỗi hash");
    verify.type = "button";
    const result = node("span", "badge", "chưa kiểm tra");
    verify.addEventListener("click", async () => {
      result.className = "badge";
      result.textContent = "đang kiểm tra…";
      try {
        const r = await getJSON("/api/audit/verify", { method: "POST" });
        result.className = `badge ${r.valid ? "ok" : "bad"}`;
        result.textContent = r.message;
      } catch (error) {
        result.className = "badge bad";
        result.textContent = error.message;
      }
    });
    bar.append(node("span", "chart-title", `MCP audit log (${data.mcp_path}) · ${data.mcp.length} bản ghi gần nhất`), verify, result);
    body.append(bar);
    if (!data.mcp.length) body.append(node("p", "empty-note", "Chưa có lời gọi MCP nào."));
    else {
      body.append(table(["Thời điểm", "Client", "Tool / resource", "Kết quả", "Lý do", "Hash"],
        data.mcp.slice(0, 200).map((e) => [when(e.ts || e.timestamp), e.client || "—", e.tool || e.action || "—",
          e.status ? badge(e.status === "ok" ? "PASS" : ["denied", "invalid"].includes(e.status) ? "FAIL" : e.status)
            : node("span", "badge", e.action || "—"),
          e.reason || "", node("span", "hash", String(e.hash || "").slice(0, 16))])));
    }
    body.append(node("h2", "", `Quyết định duyệt UC-05 (SQLite chỉ ghi thêm) · ${data.approvals.length} bản ghi`));
    if (!data.approvals.length) body.append(node("p", "empty-note", "Chưa có yêu cầu duyệt nào."));
    else {
      body.append(table(["Thời điểm", "Hành động", "Chính sách", "Mức rủi ro", "Người duyệt", "Quyết định", "Lý do"],
        data.approvals.slice(0, 200).map((e) => [when(e.timestamp), e.action, e.effect || "—",
          e.risk_level || "—", e.reviewer || "—", e.decision || "—", String(e.reason || "").slice(0, 120)])));
    }
  }
})();
