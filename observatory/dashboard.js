const $ = (id) => document.getElementById(id);
const paths = {
  down: "M5 9l7 7 7-7",
  play: "M6 4l13 8-13 8Z",
  pause: "M8 5v14M16 5v14",
  time: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 6v6l4 2",
  check: "M5 12l4 4L19 6",
  close: "M5 5l14 14M19 5 5 19",
  expand: "M3 9V3h6M15 3h6v6M3 15v6h6M21 15v6h-6",
  pulse: "M2 12h5l3-9 4 18 3-9h5",

  next: "M9 5l7 7-7 7",

  warn: "M12 3 2 21h20zM12 10v4M12 17v.2",
};
const icon = (k, s = 17) =>
  '<svg width="' +
  s +
  '" height="' +
  s +
  '" viewBox="0 0 24 24" fill="' +
  (k === "play" ? "currentColor" : "none") +
  '" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="' +
  paths[k] +
  '"/></svg>';
$("full").innerHTML = icon("expand");
$("full").onclick = () =>
  document.fullscreenElement
    ? document.exitFullscreen()
    : document.documentElement.requestFullscreen();

const h = (value) =>
  String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
const tr = (zh, en) => (location.hash === "#zh" ? zh : en);
const colors = [
  "#39dac6",
  "#aa8aff",
  "#ffb966",
  "#70abff",
  "#ff859e",
  "#c6d86e",
];
const color = (i) => colors[i % colors.length];
const fmt = (v) => v.toLocaleString("en-US", { maximumSignificantDigits: 6 });
const pct = (v) => (v === null ? "—" : (v > 0 ? "+" : "") + v.toFixed(1) + "%");
const clock = (value) =>
  [
    Math.floor(value / 3600),
    Math.floor(value / 60) % 60,
    Math.floor(value) % 60,
  ]
    .map((n) => String(n).padStart(2, "0"))
    .join(":");
const join = (items) => items.join("");
const decision = (e) =>
  ({
    baseline: tr("基线", "Baseline"),
    accepted: tr("采纳", "Accepted"),
    rejected: tr("回退", "Rejected"),
  })[e.decision] || tr("进展", "Progress");
const status = (r) =>
  ({
    running: tr("运行中", "Running"),
    completed: tr("已完成", "Completed"),
    paused: tr("暂停", "Paused"),
    blocked: tr("阻塞", "Blocked"),
    failed: tr("失败", "Failed"),
  })[r.status];
const unit = (m, v) => `${fmt(v)} ${h(m.unit)}`;
let runs,
  run,
  frames,
  trials,
  t = 0,
  metric = -1,
  tab = 0,
  filter = "all",
  timer,
  speed = 1,
  historyMode = false;
let snapshot,
  mode = "demo",
  endpoint = "",
  generation = 0,
  stale = false,
  lastSync = "",
  pollTimer;
const end = () => run.frames.length - 1;
function choose(index) {
  stop();
  run = runs[index];
  metric = -1;
  tab = 0;
  filter = "all";
  historyMode = false;
  t = end();
  render();
}
function language() {
  document.documentElement.lang = tr("zh-CN", "en");
  $("home").textContent = tr("观测台", "Dashboard");
  $("compare").textContent = tr("运行列表", "Runs");
  $("report").textContent = tr("运行摘要", "Summary");
  $("connect").textContent = tr("接入数据", "Connect");
  $("lang").textContent = tr("EN", "中文");
  $("full").ariaLabel = tr("全屏", "Full screen");
  if (mode === "demo") {
    snapshot = demoSnapshot(tr);
    runs = parseSnapshot(snapshot);
    run = runs.find((r) => r.id === run?.id) || runs[0];
    if (!historyMode) t = end();
  }
  render();
}
function sourceBadge() {
  $("demo").parentElement.dataset.mode = stale ? "error" : mode;
  $("demo").textContent = stale
    ? tr("连接异常", "Stale")
    : mode === "demo"
      ? tr("模拟数据", "Demo")
      : mode === "file"
        ? tr("离线", "Offline")
        : tr("实时", "Live");
}
function selected(e) {
  return run.metrics.filter((m) => Object.hasOwn(e.values || {}, m.key));
}
function change(e, m) {
  return e.previous
    ? pct(improvement(m, e.values[m.key], e.previous[m.key]))
    : "—";
}
function kpi(m, k) {
  const points = trials.map((e) => e.current[m.key]),
    v = points.at(-1),
    start = points[0];
  let spark = "";
  if (points.length > 1) {
    const { min, max } = bounds([points]);
    const line = points.map((n, i) => [
      (i * 140) / (points.length - 1),
      38 - (36 * (n - min)) / (max - min),
    ]);
    spark = `<svg class="spark" viewBox="0 0 144 40" preserveAspectRatio="none"><polyline points="${line.join(" ")}" fill="none" stroke="${color(k)}" stroke-width="2"/></svg>`;
  }
  return `<div class="panel kpi" style="--accent:${color(k)}"><div class="between"><b class="accent">${h(m.label)} ${m.goal === "min" ? "↓" : "↑"}</b><span class="gain">${points.length ? pct(improvement(m, v, start)) : "—"}</span></div>
 <div class="metric"><strong>${points.length ? fmt(v) : "—"}</strong><small>${h(m.unit)}</small>${spark}</div>
 <small>${tr("基线", "Baseline")} ${points.length ? fmt(start) : "—"} · ${m.goal === "min" ? tr("越低越好", "Lower is better") : tr("越高越好", "Higher is better")}</small></div>`;
}
function render() {
  sourceBadge();
  frames = run.frames.slice(0, t + 1);
  trials = frames.filter((e) => e.decision);
  const now = frames.at(-1);
  const legend = run.metrics.map(
    (m, i) =>
      `<span><i style="background:${color(i)}"></i>${h(m.label)}</span>`,
  );
  const active = historyMode
    ? timer
      ? tr("回放中", "Replaying")
      : tr("已暂停", "Paused")
    : status(run);
  $("app").innerHTML = `
 <section class="between hero"><div><div class="row"><button class="title" onclick="projects()">${h(run.name)} ${icon("down")}</button><span class="tag ${!historyMode && ["failed", "blocked"].includes(run.status) ? "warn" : ""}"><i class="dot"></i>${active}</span></div><div class="meta">${h([run.context, run.id].filter(Boolean).join(" · "))} ${(stale || mode !== "demo") && snapshot.simulated === true ? " · " + tr("模拟数据", "Simulated") : ""}</div></div>
 <div class="row"><span class="row clock">${icon("time")} ${clock(now.elapsed)}</span>${end() ? `<button class="primary" onclick="toggle()">${icon(timer ? "pause" : "play", 15)} ${timer ? tr("暂停", "Pause") : historyMode ? tr("继续", "Resume") : tr("进化回放", "Replay")}</button>` : ""}</div></section>
 ${historyMode ? `<div class="replay"><span>${t + 1} / ${end() + 1}</span><input aria-label="${tr("回放位置", "Position")}" type="range" min="0" max="${end()}" value="${t}" onchange="seek(+this.value)"><button class="outline" onclick="speed=speed===4?1:speed*2;if(timer)play();render()">${speed}×</button><button onclick="seek(end())">${tr("退出回放", "Exit replay")}</button></div>` : ""}
 <div class="pipeline panel">${join(
   run.stages.map((name, j) => {
     const visited = frames.some((e) => e.stage === j),
       current = j === now.stage && (historyMode || run.status !== "completed");
     return `${j ? '<span class="wire ' + (!visited ? "off" : "") + '"></span>' : ""}<button onclick="stageInfo(${j})" class="${current ? "current" : visited ? "" : "future"}"><span class="circle">${current ? '<i class="dot"></i>' : visited ? icon("check", 14) : ""}</span>${h(name)}</button>`;
   }),
 )}</div>
 <div class="grid"><div style="min-width:0"><div class="kpis">${join(run.metrics.map(kpi))}</div>
 <section class="panel chart"><div class="between"><h2>${tr("性能进化轨迹", "Performance history")}</h2><select aria-label="${tr("指标", "Metric")}" onchange="metric=+this.value;render()"><option value="-1">${tr("相对基线", "Improvement vs. baseline")}</option>${join(run.metrics.map((m, i) => `<option value="${i}" ${metric === i ? "selected" : ""}>${h(m.label)} (${h(m.unit)})</option>`))}</select></div>
 <div class="row legend">${metric === -1 ? join(legend) : legend[metric]}<small class="right">${tr("点击节点查看试验详情", "Select a point for trial details")}</small></div>
 <div class="plot" id="plot"></div><div class="between muted"><span>${tr("已采纳配置 · 每轮结束时", "Retained configuration after each trial")}</span><span>${tr("轮次", "Trial")} →</span></div></section></div>
 <aside class="panel feed"><div class="between"><h2 class="row"><span class="purple">${icon("pulse", 20)}</span>${tr("进化事件流", "Event feed")}</h2><select aria-label="${tr("筛选", "Filter")}" onchange="filter=this.value;events()">${join(["all", "accepted", "rejected", "progress"].map((key) => `<option value="${key}" ${key === filter ? "selected" : ""}>${key === "all" ? tr("全部事件", "All events") : decision({ decision: key })}</option>`))}</select></div><div class="events" id="events"></div></aside></div>
 <section class="panel table"><div class="tabs">${join([tr("试验记录", "Trials"), tr("里程碑", "Milestones"), tr("执行者", "Agents")].map((v, j) => `<button class="${tab === j ? "on" : ""}" onclick="tab=${j};render()">${v}</button>`))}<small class="right">${Math.max(0, trials.length - 1)} ${tr("轮", "trials")} · ${trials.filter((e) => e.decision === "accepted").length} ${tr("采纳", "accepted")}</small></div><div class="scroll" id="list"></div></section>`;
  draw();
  events();
  list();
}
function bounds(series) {
  let min = Infinity,
    max = -Infinity;
  for (const values of series)
    for (const v of values) {
      min = Math.min(min, v);
      max = Math.max(max, v);
    }
  const pad = (max - min) * 0.08 || Math.abs(max) * 0.1 || 1;
  return { min: min - pad, max: max + pad };
}
function draw() {
  const el = $("plot"),
    w = el.clientWidth,
    height = el.clientHeight;
  const indices = run.metrics
    .map((_, i) => i)
    .filter((i) =>
      metric < 0 ? trials[0]?.current[run.metrics[i].key] !== 0 : metric === i,
    );
  if (!trials.length || !indices.length) {
    el.textContent = tr(
      "等待非零基线，或选择原始指标。",
      "Waiting for a nonzero baseline. Select a metric for raw values.",
    );
    return;
  }
  const series = indices.map((i) =>
    trials.map((e) => {
      const m = run.metrics[i],
        v = e.current[m.key];
      return metric < 0 ? improvement(m, v, run.baseline[m.key]) : v;
    }),
  );
  const { min, max } = bounds(series),
    last = trials.length - 1;
  const x = (j) => 62 + ((w - 80) * j) / Math.max(1, last);
  const y = (v) => height - 28 - ((height - 44) * (v - min)) / (max - min);
  const label = (v) =>
    metric < 0 ? +v.toFixed(1) + "%" : Number(v.toPrecision(4)).toString();
  let svg = "";
  for (let k = 0; k <= 5; k++) {
    const v = min + (k * (max - min)) / 5;
    svg += `<path d="M62 ${y(v)}H${w - 18}" stroke="#303442" stroke-dasharray="4 4"/><text x="54" y="${y(v) + 4}" fill="#a6aec6" text-anchor="end" font-size="11">${label(v)}</text>`;
  }
  const step = Math.max(1, Math.ceil(last / (w / 50)));
  for (let j = 0; j <= last; j += step)
    svg += `<text x="${x(j)}" y="${height - 6}" text-anchor="middle" fill="#a6aec6" font-size="11">${j}</text>`;
  series.forEach((values, k) => {
    const c = color(indices[k]);
    let path = "",
      dots = "";
    values.forEach((v, j) => {
      path += j ? ` H${x(j)} V${y(v)}` : `M${x(j)} ${y(v)}`;
      if (j === last || (last < 60 && (!j || v !== values[j - 1])))
        dots += `<circle cx="${x(j)}" cy="${y(v)}" r="3.5" stroke="${c}" stroke-width="2" fill="${j === last ? c : "#13161f"}"/>`;
    });
    svg += `<defs><linearGradient id="g${k}" x2="0" y2="1"><stop stop-color="${c}" stop-opacity=".16"/><stop offset="1" stop-color="${c}" stop-opacity="0"/></linearGradient></defs><path d="${path} V${height - 28}H62Z" fill="url(#g${k})"/><path d="${path}" stroke="${c}" stroke-width="2.5" fill="none"/>${dots}`;
  });
  el.innerHTML = `<svg>${svg}<path id="guide" stroke="#858da9" stroke-dasharray="3 4"/></svg><div hidden class="tooltip" id="tip"></div>`;
  const pick = (e) =>
    Math.max(
      0,
      Math.min(
        last,
        Math.round(
          ((e.clientX - el.getBoundingClientRect().left - 62) * last) /
            (w - 80),
        ),
      ),
    );
  el.onpointermove = (e) => {
    const j = pick(e),
      tip = $("tip"),
      item = trials[j];
    tip.hidden = false;
    tip.innerHTML =
      `#${j} · ${h(item.title)} · ${decision(item)}` +
      join(
        indices.map(
          (i) =>
            `<br><span style="color:${color(i)}">${h(run.metrics[i].label)} · ${unit(run.metrics[i], item.current[run.metrics[i].key])}</span>`,
        ),
      );
    tip.style.left =
      Math.max(0, Math.min(w - tip.offsetWidth, x(j) + 10)) + "px";
    $("guide").setAttribute("d", `M${x(j)} 10V${height - 28}`);
  };
  el.onpointerleave = () => {
    $("tip").hidden = true;
    $("guide").removeAttribute("d");
  };
  el.onclick = (e) => detail(trials[pick(e)].index);
}

function events() {
  const rows = frames
    .filter((e) => filter === "all" || (e.decision || "progress") === filter)
    .reverse();
  $("events").innerHTML =
    join(
      rows.map((e) => {
        const [symbol, c] =
          e.decision === "accepted"
            ? ["check", "var(--g)"]
            : e.decision === "rejected"
              ? ["warn", "#ffad77"]
              : ["pulse", "var(--d)"];
        return `<button class="event" onclick="detail(${e.index})"><span class="glyph" style="color:${c}">${icon(symbol, 16)}</span><span style="flex:1"><span class="between"><b>${decision(e)} ${e.decision ? "· #" + e.trial : ""}</b><time>${clock(e.elapsed)}</time></span><p>${h(e.title)}</p><small>${h(e.agent || run.stages[e.stage])} ${e.previous ? join(selected(e).map((m) => ` · ${h(m.label)} ${change(e, m)}`)) : ""}</small></span></button>`;
      }),
    ) || tr("暂无匹配事件", "No matching events");
}
function table(headers, rows) {
  return `<div class="scroll"><table><thead><tr>${join(headers.map((v) => `<th>${v}</th>`))}</tr></thead><tbody>${join(rows.map((row) => `<tr>${join(row.map((v) => `<td>${v}</td>`))}</tr>`))}</tbody></table></div>`;
}
function list() {
  if (tab === 2) {
    const agents = new Map();
    for (const e of frames)
      if (e.agent)
        agents.set(e.agent, {
          count: (agents.get(e.agent)?.count || 0) + 1,
          e,
        });
    $("list").innerHTML = agents.size
      ? table(
          [
            tr("执行者", "Agent"),
            tr("事件", "Events"),
            tr("最近工作", "Latest activity"),
            tr("耗时", "Elapsed"),
          ],
          Array.from(agents, ([agent, { count, e }]) => [
            h(agent),
            count,
            h(e.title),
            clock(e.elapsed),
          ]),
        )
      : tr("未提供执行者信息", "No agent metadata");
    return;
  }
  const rows = trials
    .filter((e) => !tab || e.decision !== "rejected")
    .reverse();
  $("list").innerHTML = rows.length
    ? table(
        [
          "#",
          tr("阶段", "Stage"),
          tr("试验", "Trial"),
          tr("候选值", "Candidate"),
          tr("相对对照组收益", "Gain vs. control"),
          tr("决策", "Decision"),
        ],
        rows.map((e) => [
          e.trial,
          h(run.stages[e.stage]),
          `<button onclick="detail(${e.index})">${h(e.title)} ${icon("next", 13)}</button>`,
          selected(e)
            .map((m) => h(m.label) + " " + unit(m, e.values[m.key]))
            .join("<br>"),
          selected(e)
            .map((m) => change(e, m))
            .join("<br>"),
          `<span class="${e.decision === "rejected" ? "warn" : "green"}">${decision(e)}</span>`,
        ]),
      )
    : tr("尚未建立基线", "Waiting for baseline");
}
function stop() {
  clearInterval(timer);
  timer = null;
}
function seek(n) {
  stop();
  t = n;
  historyMode = n < end();
  render();
}
function play() {
  stop();
  timer = setInterval(() => {
    if (++t >= end()) seek(end());
    else render();
  }, 1500 / speed);
}
function toggle() {
  if (timer) stop();
  else {
    if (!historyMode) {
      t = 0;
      historyMode = true;
      filter = "all";
    }
    play();
  }
  render();
}
function show(title, body) {
  if (timer) {
    stop();
    render();
  }
  $("modal").innerHTML =
    `<div class="between"><h2>${title}</h2><button class="icon" aria-label="${tr("关闭", "Close")}" onclick="$('modal').close()">${icon("close")}</button></div>${body}`;
  $("modal").showModal();
}
function projects() {
  show(
    tr("运行列表", "Runs"),
    join(
      runs.map(
        (r, i) =>
          `<button class="choice" onclick="$('modal').close();choose(${i})"><span>${h(r.name)}<br><small>${h(r.id)} · ${h(r.context || "")}</small></span><span>${status(r)} ${icon("next")}</span></button>`,
      ),
    ),
  );
}
function checks() {
  const now = frames.at(-1);
  show(
    tr("运行摘要", "Run summary"),
    `<p>${h(run.name)} · ${h(run.stages[now.stage])} · ${clock(now.elapsed)}</p>` +
      table(
        [
          tr("指标", "Metric"),
          tr("基线", "Baseline"),
          tr("当前", "Retained"),
          tr("收益", "Gain"),
        ],
        run.metrics.map((m) => [
          h(m.label),
          ...(now.current
            ? [
                unit(m, run.baseline[m.key]),
                unit(m, now.current[m.key]),
                pct(improvement(m, now.current[m.key], run.baseline[m.key])),
              ]
            : ["—", "—", "—"]),
        ]),
      ) +
      `<p>${h(now.detail || now.title)}</p>`,
  );
}
const jump = (i) =>
  `<button class="outline" onclick="$('modal').close();seek(${i})">${tr("定位到此事件", "Jump to event")}</button>`;
function stageInfo(j) {
  const first = run.frames.find((e) => e.stage === j);
  show(
    h(run.stages[j]),
    first
      ? `<p>${clock(first.elapsed)} · ${h(first.title)}</p>${jump(first.index)}`
      : tr("暂无记录", "No events yet"),
  );
}
function detail(i) {
  const e = run.frames[i];
  show(
    h(e.title),
    `<p>${decision(e)} · ${h(run.stages[e.stage])} · ${h(e.agent || "")} ${clock(e.elapsed)}</p>${e.detail ? `<p>${h(e.detail)}</p>` : ""}` +
      (e.decision
        ? table(
            [
              tr("指标", "Metric"),
              tr("对照", "Control"),
              tr("实测", "Measured"),
              tr("收益", "Gain"),
            ],
            selected(e).map((m) => [
              h(m.label),
              e.previous ? unit(m, e.previous[m.key]) : "—",
              unit(m, e.values[m.key]),
              change(e, m),
            ]),
          )
        : "") +
      jump(i),
  );
}
function sources() {
  show(
    tr("接入数据", "Connect data"),
    `<p>${tr("导入 v1 JSON 快照，或连接同源 HTTP 地址。每 3 秒刷新，回放期间暂停同步。", "Import a v1 JSON snapshot or connect a same-origin HTTP endpoint. Refreshes every 3 seconds except during replay.")}</p>
 <div class="actions row"><input type="file" accept=".json,application/json" id="upload" hidden><button class="outline" onclick="$('upload').click()">${tr("导入 JSON", "Import JSON")}</button><button class="outline" onclick="download()">${tr("导出快照", "Export snapshot")}</button><button class="outline" onclick="useDemo()">${tr("恢复示例", "Use demo")}</button></div>
 <form id="form"><input type="text" id="url" aria-label="URL" required placeholder="/snapshot.json"><div class="row actions"><button class="primary">${tr("连接", "Connect")}</button><small>${h(lastSync)}</small></div></form>
 <p id="problem" role="alert"></p><small>${tr("在本地文件模式下请使用 JSON 导入。接入说明见 README.md。", "Use file import when opened from disk. See README.md for the integration guide.")}</small>`,
  );
  $("url").value = endpoint;
  $("upload").onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      const data = JSON.parse(await file.text()),
        parsed = parseSnapshot(data);
      disconnect();
      mode = "file";
      snapshot = data;
      runs = parsed;
      $("modal").close();
      choose(0);
    } catch (err) {
      $("problem").textContent = err.message;
    }
  };
  $("form").onsubmit = (e) => {
    e.preventDefault();
    try {
      connect($("url").value);
      $("modal").close();
    } catch (err) {
      $("problem").textContent = err.message;
    }
  };
}
function download() {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(snapshot, null, 2)], { type: "application/json" }),
  );
  a.download = "infra-rsi.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function disconnect() {
  generation++;
  clearTimeout(pollTimer);
  stale = false;
  lastSync = "";
  endpoint = "";
  $("status").textContent = "";
}
function useDemo() {
  disconnect();
  mode = "demo";
  $("modal").close();
  snapshot = demoSnapshot(tr);
  runs = parseSnapshot(snapshot);
  choose(0);
}
function connect(path) {
  const url = new URL(path, location.href);
  if (
    !["http:", "https:"].includes(url.protocol) ||
    url.origin !== location.origin ||
    url.username ||
    url.password
  )
    throw Error(tr("请使用同源 HTTP(S) 地址", "Use a same-origin HTTP(S) URL"));
  disconnect();
  seek(end());
  endpoint = url.href;
  $("status").textContent = tr(
    "连接中，当前画面仍为上次数据…",
    "Connecting. Showing the previous snapshot…",
  );
  poll(generation);
}
async function poll(token) {
  if (token !== generation) return;
  try {
    if (historyMode || $("modal").open) return;
    const res = await fetch(endpoint, {
      cache: "no-store",
      redirect: "error",
      credentials: "omit",
      signal: AbortSignal.timeout(8000),
    });
    if (!res.ok) throw Error("HTTP " + res.status);
    const data = await res.json();
    if (token !== generation || historyMode || $("modal").open) return;
    const parsed = parseSnapshot(data);
    const existing =
      mode === "live" ? parsed.findIndex((r) => r.id === run.id) : -1;
    const same =
      mode === "live" && JSON.stringify(snapshot) === JSON.stringify(data);
    lastSync = tr("上次同步 ", "Last sync ") + new Date().toLocaleTimeString();
    stale = false;
    mode = "live";
    $("status").textContent = "";
    sourceBadge();
    if (same) return;
    const scroll = $("events").scrollTop;
    snapshot = data;
    runs = parsed;
    if (existing === -1) choose(0);
    else {
      run = runs[existing];
      t = end();
      if (metric >= run.metrics.length) metric = -1;
      render();
      $("events").scrollTop = scroll;
    }
  } catch (err) {
    if (token !== generation) return;
    stale = true;
    sourceBadge();
    $("status").textContent =
      tr(
        "刷新失败，保留上次画面，3 秒后重试。",
        "Refresh failed. Keeping previous view and retrying in 3s. ",
      ) +
      lastSync +
      " · " +
      err.message;
  } finally {
    if (token === generation) pollTimer = setTimeout(() => poll(token), 3000);
  }
}
language();
window.addEventListener("resize", draw);
window.addEventListener("hashchange", language);
const source = new URLSearchParams(location.search).get("source");
if (source) {
  try {
    connect(source);
  } catch (err) {
    $("status").textContent = err.message;
  }
}
