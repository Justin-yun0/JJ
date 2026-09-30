(() => {
  const $ = (id) => document.getElementById(id);
  const IMG = /\.(jpe?g|png|webp|bmp|gif|tiff?|heic|heif|avif)$/i;
  const VID = /\.(mp4|mov|m4v|mkv|webm|avi|mts|m2ts|3gp|wmv|flv|mpe?g|ts)$/i;
  const AUD = /\.(mp3|wav|m4a|aac|flac|ogg|opus|wma)$/i;
  const STAGES = [["ingest", "불러오기"], ["analyze", "장면 분석"], ["speech", "음성 인식"], ["youtube", "유튜브 학습"],
    ["plan", "AI 연출"], ["music", "AI 작곡"], ["edit", "편집"], ["render", "렌더링"], ["audio", "사운드 믹싱"], ["finish", "마무리"]];
  const EXAMPLES = [
    "잔잔하고 따뜻한 감성으로 3분", "신나게 빠른 템포로 1분", "인트로는 시네마틱하게", "하이라이트 먼저 보여주고 시작",
    "날짜별로 챕터 나눠줘", "자막은 예능 자막으로 크게", "필름 느낌 색감", "음악 없이 현장음 살려서",
    "마지막에 '또 만나요' 문구", "구독 버튼 넣은 엔딩, 최종 화면 20초", "캠코더 감성, 날짜 스탬프", "흑백으로 영화처럼",
  ];
  let info = null;
  let entries = [];           // dropped files to upload: {file, path}
  let locals = [];            // folders/files on this PC, read in place: scan results {path, name, images, ...}
  let upload = null;          // current upload session {id, done: Set} (reset whenever the dropped files change)
  let style = "auto";
  const picks = { intro_style: "auto", chapter_style: "auto", caption_style: "auto", look: "auto", outro_style: "auto" };
  let jobId = null, timer = null, remixFrom = null, lastJob = null, topicTouched = false, interpTimer = null;

  const H = { "X-Requested-With": "aivideo" };
  async function api(path, opts = {}) {
    const o = Object.assign({}, opts);
    if (o.json !== undefined) {
      o.body = JSON.stringify(o.json);
      o.headers = Object.assign({ "Content-Type": "application/json" }, H, o.headers || {});
      delete o.json;
      o.method = o.method || "POST";
    } else if (o.method && o.method !== "GET") {
      o.headers = Object.assign({}, H, o.headers || {});
    }
    const res = await fetch(path, o);
    let data = null;
    try { data = await res.json(); } catch { data = {}; }
    if (!res.ok) throw new Error((data && data.error) || `오류 (${res.status})`);
    return data;
  }
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (s) => {
    if (s == null) return "";
    s = Math.max(0, Math.round(s));
    const m = Math.floor(s / 60), r = s % 60;
    return m ? `${m}분 ${r}초` : `${r}초`;
  };
  const fmtViews = (n) => n >= 1e8 ? (n / 1e8).toFixed(1) + "억" : n >= 1e4 ? Math.round(n / 1e4) + "만" : n.toLocaleString();
  const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`;
  const aspectNow = () => ($("aspect").value === "9:16" || style === "shorts") ? "9:16" : "16:9";

  // ------------------------------------------------------------------ status & settings
  function renderStatus() {
    const yt = info.youtube || {};
    const chips = [
      [yt.key, yt.key ? "유튜브 학습 연결됨" : "유튜브 키 필요"],
      [info.claude, info.claude ? "Claude AI 연결됨" : "오프라인 AI"],
      [!!info.whisper, info.whisper ? "음성 자막 가능" : info.whisper_error ? "음성 자막: 구성요소 오류" : "음성 자막: 미설치",
        info.whisper_error || ""],
    ];
    $("status").innerHTML = chips.map(([on, t, tip]) => `<span class="chip ${on ? "on" : ""}" title="${esc(tip || "")}"><i></i>${t}</span>`).join("");
    $("yt-nokey").classList.toggle("hidden", !!yt.key);
    $("yt-panel").classList.toggle("dim", !yt.key);
    $("set-yt-now").textContent = yt.key ? `저장된 키: ${yt.masked} · 오늘 사용량 약 ${yt.quota_used}/10000` : "저장된 키 없음";
    $("set-claude-now").textContent = info.anthropic_key ? `저장된 키: ${info.anthropic_key}` : "저장된 키 없음 (없어도 모든 기능 동작)";
  }
  function openSettings() { $("set-msg").classList.add("hidden"); $("settings").showModal(); }
  $("open-settings").onclick = openSettings;
  $("yt-setkey").onclick = openSettings;
  $("set-save").addEventListener("click", async (e) => {
    e.preventDefault();
    const body = {};
    if ($("set-yt").value.trim()) body.youtube_key = $("set-yt").value.trim();
    if ($("set-claude").value.trim()) body.anthropic_key = $("set-claude").value.trim();
    if (!Object.keys(body).length) { $("settings").close(); return; }
    $("set-save").disabled = true;
    try {
      const data = await api("/api/settings", { json: body });
      Object.assign(info, data);
      renderStatus();
      $("set-msg").textContent = data.message || "저장했습니다.";
      $("set-msg").className = /실패|올바르지/.test(data.message || "") ? "err" : "ok";
      $("set-yt").value = ""; $("set-claude").value = "";
    } catch (err) {
      $("set-msg").textContent = err.message; $("set-msg").className = "err";
    } finally { $("set-save").disabled = false; }
  });

  // ------------------------------------------------------------------ options UI
  function fillSelect(el, items, withAuto = true, autoLabel = "자동") {
    el.innerHTML = (withAuto ? `<option value="auto">${autoLabel}</option>` : "") +
      items.map((o) => `<option value="${esc(o.value)}" title="${esc(o.description || "")}">${esc(o.label)}</option>`).join("");
  }
  function picker(elId, key, kind, items, extras = []) {
    const el = $(elId);
    const all = [{ value: "auto", label: "자동", description: "스타일·요청사항에 맞게" }].concat(extras, items);
    el.innerHTML = all.map((o) => {
      const img = (o.value === "auto" || o.value === "none") ? `<div class="pv-text">${o.value === "auto" ? "AUTO" : "없음"}</div>`
        : `<img loading="lazy" data-kind="${kind}" data-name="${esc(o.value)}" alt="">`;
      return `<button type="button" class="pick ${picks[key] === o.value ? "sel" : ""}" data-v="${esc(o.value)}" title="${esc(o.description || "")}">${img}<b>${esc(o.label)}</b><small>${esc(o.description || "")}</small></button>`;
    }).join("");
    el.querySelectorAll(".pick").forEach((b) => b.addEventListener("click", () => {
      picks[key] = b.dataset.v;
      el.querySelectorAll(".pick").forEach((x) => x.classList.toggle("sel", x === b));
      summarize();
    }));
    refreshPreviews(el);
  }
  function refreshPreviews(root = document) {
    const asp = aspectNow();
    const st = style === "auto" ? "vlog" : style;
    root.querySelectorAll("img[data-kind]").forEach((im) => {
      const src = `/api/preview/${im.dataset.kind}/${encodeURIComponent(im.dataset.name)}.jpg?aspect=${encodeURIComponent(asp)}&style=${st}`;
      if (im.getAttribute("src") !== src) im.src = src;
      im.parentElement.classList.toggle("vertical", asp === "9:16");
    });
  }
  function renderStyles() {
    const list = [{ value: "auto", label: "AI 자동 추천", description: "사진·영상과 요청사항을 보고 가장 어울리는 스타일을 AI가 고릅니다." }]
      .concat(info.options.styles);
    $("styles").innerHTML = list.map((s) => `<button type="button" class="style ${s.value === style ? "sel" : ""}" data-name="${s.value}">
      ${s.value === "auto" ? '<div class="pv-text">AUTO</div>' : `<img loading="lazy" data-kind="style" data-name="${s.value}" alt="">`}
      <b>${esc(s.label)}</b><small>${esc(s.description)}</small></button>`).join("");
    document.querySelectorAll(".style").forEach((b) => b.addEventListener("click", () => {
      style = b.dataset.name;
      document.querySelectorAll(".style").forEach((x) => x.classList.toggle("sel", x === b));
      if (style === "shorts") $("aspect").value = "9:16";
      refreshPreviews();
      summarize();
    }));
    refreshPreviews($("styles"));
  }
  function summarize() {
    const lab = (arr, v) => (arr.find((o) => o.value === v) || { label: "자동" }).label;
    const o = info.options;
    const st = o.styles.find((s) => s.value === style);
    const auto = (v, def) => v === "auto" ? `자동${def ? ` (${def})` : ""}` : null;
    $("sum-intro").textContent = auto(picks.intro_style, st && lab(o.intro_styles, st.intro)) || (picks.intro_style === "none" ? "없음" : lab(o.intro_styles, picks.intro_style));
    $("sum-chapter").textContent = `${lab(o.chapter_modes, $("chapters").value)} · ` + (auto(picks.chapter_style, st && lab(o.chapter_styles, st.chapter_style)) || lab(o.chapter_styles, picks.chapter_style));
    $("sum-look").textContent = `${$("transition_style").selectedOptions[0].text} · ` + (auto(picks.look, st && lab(o.looks, st.look)) || lab(o.looks, picks.look));
    $("sum-caption").textContent = auto(picks.caption_style, st && lab(o.caption_styles, st.caption_style)) || lab(o.caption_styles, picks.caption_style);
    $("sum-music").textContent = $("music").selectedOptions[0].text + " · " + $("music_genre").selectedOptions[0].text;
    $("sum-outro").textContent = auto(picks.outro_style) || lab(o.outro_styles, picks.outro_style);
  }
  ["chapters", "transition_style", "music", "music_genre"].forEach((id) => $(id).addEventListener("change", summarize));
  $("aspect").addEventListener("change", () => refreshPreviews());
  $("duration").addEventListener("change", () => $("dur-custom").classList.toggle("hidden", $("duration").value !== "custom"));
  $("caption_size").addEventListener("input", () => ($("cs-out").textContent = Math.round($("caption_size").value * 100) + "%"));
  $("music_volume").addEventListener("input", () => ($("mv-out").textContent = Math.round($("music_volume").value * 100) + "%"));

  async function loadInfo() {
    info = await api("/api/info");
    renderStatus();
    const o = info.options;
    fillSelect($("chapters"), o.chapter_modes.filter((x) => x.value !== "auto"), true, "자동 (AI가 판단)");
    fillSelect($("transition_style"), o.transition_styles, true, "스타일에 맞게 자동");
    document.querySelectorAll(".tri-sel").forEach((el) => {
      el.innerHTML = '<option value="auto">자동</option><option value="on">켜기</option><option value="off">끄기</option>';
    });
    picker("pick-intro", "intro_style", "intro", o.intro_styles.filter((x) => x.value !== "shorts"),
      [{ value: "none", label: "인트로 없음", description: "제목 화면 없이 바로 시작" }]);
    picker("pick-chapter", "chapter_style", "chapter", o.chapter_styles);
    picker("pick-caption", "caption_style", "caption", o.caption_styles);
    picker("pick-look", "look", "look", o.looks);
    picker("pick-outro", "outro_style", "outro", o.outro_styles);
    renderStyles();
    summarize();
    if (!info.picker) {
      $("local-pick").querySelector(".row").classList.add("hidden");
      $("local-pick").querySelector("p").textContent = "아래 칸에 폴더 경로를 붙여 넣으면 업로드 없이 그 자리에서 바로 읽습니다.";
    }
    $("examples").innerHTML = EXAMPLES.map((e) => `<button type="button" class="chip-btn">${esc(e)}</button>`).join("");
    $("examples").querySelectorAll(".chip-btn").forEach((b) => b.addEventListener("click", () => {
      const t = $("request");
      t.value = (t.value.trim() ? t.value.trim().replace(/[.,]?$/, ", ") : "") + b.textContent;
      t.dispatchEvent(new Event("input"));
      t.focus();
    }));
    loadHistory();
  }

  // ------------------------------------------------------------------ folders on this PC (no upload)
  const fmtBytes = (b) => b >= 1e9 ? (b / 1e9).toFixed(1) + "GB" : b >= 1e6 ? Math.round(b / 1e6) + "MB" : Math.max(1, Math.round(b / 1e3)) + "KB";
  function addLocal(data) {
    const known = new Set(locals.flatMap((x) => x.paths || [x.path]));
    const fresh = (data.sources || []).filter((src) => !known.has(src.path));
    const files = fresh.filter((x) => x.kind === "file");
    fresh.filter((x) => x.kind !== "file").forEach((src) => locals.push(src));
    if (files.length === 1) locals.push(files[0]);
    else if (files.length > 1) {             // files chosen together stay one row
      const sum = (k) => files.reduce((a, x) => a + x[k], 0);
      const dir = files[0].path.replace(/[\\/][^\\/]*$/, "");
      locals.push({ kind: "files", name: `선택한 파일 ${files.length}개`, path: dir, paths: files.map((x) => x.path),
        images: sum("images"), videos: sum("videos"), audio: sum("audio"), bytes: sum("bytes"), folders: [] });
    }
    renderLocals();
  }
  function renderLocals() {
    const box = $("local-list");
    box.classList.toggle("hidden", locals.length === 0);
    const tot = locals.reduce((a, x) => ({ i: a.i + x.images, v: a.v + x.videos, m: a.m + x.audio, b: a.b + x.bytes }), { i: 0, v: 0, m: 0, b: 0 });
    box.innerHTML = locals.map((x, k) => `<div class="src">
        <span class="ico">${x.kind === "folder" ? "📁" : "🖼"}</span>
        <div><b>${esc(x.name)}</b><span class="path" title="${esc(x.path)}">${esc(x.path)}</span>
          <div class="counts">사진 ${x.images}장 · 영상 ${x.videos}개${x.audio ? ` · 음악 ${x.audio}개` : ""} · ${fmtBytes(x.bytes)}</div>
          ${x.folders && x.folders.length > 1 ? `<div class="chaps">${x.folders.slice(0, 12).map((f) => `<span>${esc(f.name)}</span>`).join("")}</div>` : ""}
        </div>
        <button type="button" class="btn small ghost" data-k="${k}">빼기</button></div>`).join("") +
      (locals.length > 1 ? `<div class="local-total">모두 합쳐 사진 ${tot.i}장 · 영상 ${tot.v}개 · ${fmtBytes(tot.b)}</div>` : "") +
      (tot.i + tot.v > 0 ? `<div class="local-total">업로드 없이 이 위치에서 바로 읽습니다.</div>` : "");
    box.querySelectorAll("button[data-k]").forEach((b) => b.addEventListener("click", () => { locals.splice(+b.dataset.k, 1); renderLocals(); }));
    if (tot.m && $("music").value === "auto") { $("music").value = "file"; summarize(); }
    updateGo();
  }
  async function pickLocal(mode, btn) {
    $("err").classList.add("hidden");
    const label = btn.textContent;
    btn.disabled = true; btn.textContent = "선택 창을 확인하세요...";
    try {
      const data = await api("/api/local/pick", { json: { mode } });
      addLocal(data);
    } catch (e) {
      $("err").textContent = e.message; $("err").classList.remove("hidden");
    } finally { btn.disabled = false; btn.textContent = label; }
  }
  $("pick-local-folder").onclick = () => pickLocal("folder", $("pick-local-folder"));
  $("pick-local-files").onclick = () => pickLocal("files", $("pick-local-files"));
  async function addPath() {
    const v = $("local-path").value.trim();
    if (!v) return;
    $("err").classList.add("hidden");
    try {
      addLocal(await api("/api/local/scan", { json: { paths: v.split(/\n+/).map((x) => x.trim()).filter(Boolean) } }));
      $("local-path").value = "";
    } catch (e) { $("err").textContent = e.message; $("err").classList.remove("hidden"); }
  }
  $("add-path").onclick = addPath;
  $("local-path").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); addPath(); } });

  // ------------------------------------------------------------------ dropped files (uploaded)
  function addEntry(file, path) {
    if (!(IMG.test(file.name) || VID.test(file.name) || AUD.test(file.name) || /^(image|video|audio)\//.test(file.type))) return;
    if (entries.some((x) => x.file.name === file.name && x.file.size === file.size && x.path === path)) return;
    entries.push({ file, path: path || "" });
    upload = null;
  }
  function readEntry(entry, out) {
    return new Promise((resolve) => {
      if (entry.isFile) {
        entry.file((f) => { out.push({ file: f, path: entry.fullPath.replace(/^\//, "") }); resolve(); }, () => resolve());
      } else if (entry.isDirectory) {
        const reader = entry.createReader();
        const all = [];
        const next = () => reader.readEntries(async (batch) => {
          if (!batch.length) { for (const e of all) await readEntry(e, out); resolve(); return; }
          all.push(...batch); next();
        }, () => resolve());
        next();
      } else resolve();
    });
  }
  async function handleDrop(dt) {
    const items = dt.items ? Array.from(dt.items).map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean) : [];
    if (items.length && items.some((e) => e.isDirectory)) {
      const out = [];
      for (const e of items) await readEntry(e, out);
      out.forEach(({ file, path }) => addEntry(file, path.includes("/") ? path : ""));
    } else {
      Array.from(dt.files).forEach((f) => addEntry(f, ""));
    }
    render();
  }
  function render() {
    const grid = $("grid");
    grid.innerHTML = "";
    let nImg = 0, nVid = 0, nAud = 0;
    const show = entries.slice(0, 120);
    entries.forEach((en) => {
      const f = en.file;
      if (AUD.test(f.name) || f.type.startsWith("audio/")) nAud++;
      else if (VID.test(f.name) || f.type.startsWith("video/")) nVid++;
      else nImg++;
    });
    show.forEach((en, i) => {
      const f = en.file;
      const tile = document.createElement("div");
      tile.className = "tile";
      const isAud = AUD.test(f.name) || f.type.startsWith("audio/");
      const isVid = !isAud && (VID.test(f.name) || f.type.startsWith("video/"));
      if (isAud) { tile.classList.add("audio"); tile.textContent = "배경음악 · " + f.name; }
      else if (isVid) {
        const v = document.createElement("video");
        v.src = URL.createObjectURL(f) + "#t=0.5"; v.muted = true; v.preload = "metadata";
        tile.appendChild(v);
        tile.insertAdjacentHTML("beforeend", '<span class="badge">영상</span>');
      } else if (/\.(heic|heif)$/i.test(f.name)) { tile.classList.add("audio"); tile.textContent = "HEIC · " + f.name; }
      else { const im = document.createElement("img"); im.loading = "lazy"; im.src = URL.createObjectURL(f); tile.appendChild(im); }
      if (en.path && en.path.includes("/")) {
        const parts = en.path.split("/");
        tile.insertAdjacentHTML("beforeend", `<span class="badge folder">${esc(parts[parts.length - 2])}</span>`);
      }
      const x = document.createElement("button");
      x.className = "x"; x.type = "button"; x.textContent = "✕"; x.title = "빼기";
      x.onclick = (e) => { e.preventDefault(); entries.splice(i, 1); upload = null; render(); };
      tile.appendChild(x);
      grid.appendChild(tile);
    });
    const sum = $("summary");
    sum.classList.toggle("hidden", entries.length === 0);
    const folders = new Set(entries.map((e) => e.path.split("/").slice(-2, -1)[0]).filter(Boolean));
    const bytes = entries.reduce((a, e) => a + e.file.size, 0);
    sum.textContent = `올릴 파일: 사진 ${nImg}장 · 영상 ${nVid}개` + (nAud ? ` · 배경음악 ${nAud}개` : "") + ` · ${fmtBytes(bytes)}` +
      (folders.size > 1 ? ` · 폴더 ${folders.size}개 (폴더별 챕터 가능)` : "") + (entries.length > show.length ? ` · 미리보기는 ${show.length}개만 표시` : "");
    $("clear-files").classList.toggle("hidden", entries.length === 0);
    updateGo();
    if (nAud && $("music").value === "auto") { $("music").value = "file"; summarize(); }
  }
  function updateGo() {
    const n = entries.filter((e) => !(AUD.test(e.file.name) || e.file.type.startsWith("audio/"))).length +
      locals.reduce((a, x) => a + x.images + x.videos, 0);
    $("go").disabled = !(remixFrom || n > 0);
  }
  const drop = $("drop");
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => handleDrop(e.dataTransfer));
  $("file").addEventListener("change", (e) => { Array.from(e.target.files).forEach((f) => addEntry(f, "")); e.target.value = ""; render(); });
  $("pick-folder").onclick = () => $("folder").click();
  $("folder").addEventListener("change", (e) => {
    Array.from(e.target.files).forEach((f) => addEntry(f, f.webkitRelativePath || ""));
    e.target.value = ""; render();
  });
  $("clear-files").onclick = () => { entries = []; upload = null; render(); };

  // one streamed request per file, 3 at a time, each retried; a new click resumes where it stopped
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  async function uploadEntries(show) {
    if (!upload) upload = { id: (await api("/api/uploads", { method: "POST" })).id, done: new Set() };
    const used = new Set();
    const items = entries.map((en, i) => {
      let rel = (en.path || en.file.name).replace(/^\/+/, "");
      if (used.has(rel)) rel = rel.replace(/([^/]+)$/, `${i}_$1`);
      used.add(rel);
      return { en, rel };
    });
    const total = items.reduce((a, it) => a + it.en.file.size, 0) || 1;
    const loaded = new Map();
    let doneBytes = 0, doneFiles = 0;
    items.forEach((it) => { if (upload.done.has(it.rel)) { doneBytes += it.en.file.size; doneFiles++; } });
    const report = () => {
      let cur = doneBytes; loaded.forEach((v) => { cur += v; });
      show(Math.min(1, cur / total), doneFiles, items.length, cur, total);
    };
    const put = (it) => new Promise((resolve, reject) => {
      const f = it.en.file;
      const xhr = new XMLHttpRequest();
      xhr.open("PUT", `/api/uploads/${upload.id}/file?path=${encodeURIComponent(it.rel)}&size=${f.size}&mtime=${f.lastModified || 0}`);
      xhr.setRequestHeader("X-Requested-With", "aivideo");
      xhr.setRequestHeader("Content-Type", "application/octet-stream");
      xhr.upload.onprogress = (e) => { loaded.set(it.rel, e.loaded); report(); };
      xhr.onload = () => {
        loaded.delete(it.rel);
        if (xhr.status < 300 || xhr.status === 415) {
          doneBytes += f.size; doneFiles++; upload.done.add(it.rel); report(); resolve();
        } else {
          let d = {}; try { d = JSON.parse(xhr.responseText); } catch { }
          const err = new Error(d.error || `오류 (${xhr.status})`); err.gone = xhr.status === 404; reject(err);
        }
      };
      xhr.onerror = () => { loaded.delete(it.rel); report(); reject(new Error("연결이 끊겼습니다")); };
      xhr.send(f);
    });
    const queue = items.filter((it) => !upload.done.has(it.rel));
    const lane = async () => {
      while (queue.length) {
        const it = queue.shift();
        for (let attempt = 0; ; attempt++) {
          try { await put(it); break; } catch (e) {
            if (e.gone) { upload = null; throw new Error("작업 폴더가 바뀌었습니다. [AI로 영상 만들기]를 한 번 더 눌러 주세요."); }
            if (attempt >= 3) throw new Error(`"${it.en.file.name}"을(를) 올리지 못했습니다 (${e.message}). 다시 누르면 올린 파일은 건너뛰고 이어서 올립니다.`);
            await sleep(1000 * 2 ** attempt);
          }
        }
      }
    };
    report();
    await Promise.all([lane(), lane(), lane()]);
    return upload.id;
  }

  // ------------------------------------------------------------------ request interpretation
  $("request").addEventListener("input", () => {
    clearTimeout(interpTimer);
    interpTimer = setTimeout(interpret, 350);
  });
  async function interpret() {
    const text = $("request").value.trim();
    if (!text) { $("interp").classList.add("hidden"); return; }
    try {
      const it = await api("/api/interpret", { json: { request: text, lang: $("lang").value } });
      $("interp").classList.remove("hidden");
      $("interp-notes").innerHTML = it.notes.length ? it.notes.map((n) => `<span class="tag">✓ ${esc(n)}</span>`).join("")
        : '<span class="muted">아직 반영할 설정을 찾지 못했어요. 분위기·길이·인트로·자막·음악·색감·챕터 등을 적어 보세요.</span>';
      const un = $("interp-unknown");
      un.classList.toggle("hidden", !it.unknown.length);
      un.innerHTML = it.unknown.length ? `이해하지 못한 부분: ${it.unknown.map((u) => `<b>${esc(u)}</b>`).join(", ")}` +
        (info.claude ? " (Claude가 영상 만들 때 다시 읽어요)" : " · 다르게 표현하거나 아래에서 직접 골라 주세요") : "";
      if (!topicTouched) $("yt-topic").value = it.topic || "";
    } catch (e) { console.warn(e); }
  }
  $("yt-topic").addEventListener("input", () => (topicTouched = true));

  // ------------------------------------------------------------------ YouTube learning preview
  $("yt-go").onclick = async () => {
    $("yt-err").classList.add("hidden");
    $("yt-go").disabled = true;
    $("yt-go").textContent = "분석 중...";
    try {
      const st = style === "auto" ? "" : style;
      const p = await api("/api/youtube/learn", { json: { topic: $("yt-topic").value.trim(), style: st, lang: $("lang").value } });
      $("yt-result").classList.remove("hidden");
      $("yt-summary").innerHTML = p.summary.map((s) => `<li>${esc(s)}</li>`).join("");
      $("yt-examples").innerHTML = p.examples.slice(0, 8).map((e) => `<a class="yt-card" href="${esc(e.url)}" target="_blank" rel="noopener">
        <img loading="lazy" src="${esc(e.thumb)}" alt=""><span class="yt-dur">${mmss(e.duration)}</span>
        <b>${esc(e.title)}</b><small>${esc(e.channel)} · 조회수 ${fmtViews(e.views)}회</small></a>`).join("");
      if (info.youtube) info.youtube.quota_used = p.quota_used;
      renderStatus();
    } catch (e) {
      $("yt-err").textContent = e.message; $("yt-err").classList.remove("hidden");
    } finally { $("yt-go").disabled = false; $("yt-go").textContent = "미리 분석해 보기"; }
  };

  // ------------------------------------------------------------------ collect & submit
  function durationValue() {
    const v = $("duration").value;
    if (v === "auto") return "auto";
    if (v === "custom") return Math.min(600, Math.max(5, (+$("dur-min").value || 0) * 60 + (+$("dur-sec").value || 0)));
    return +v;
  }
  function collect() {
    const o = {
      style, aspect: $("aspect").value, duration: durationValue(), title: $("title").value.trim(), date: $("shoot_date").value, pace: +$("pace").value,
      quality: $("quality").value, request: $("request").value.trim(), youtube: $("yt-on").checked,
      youtube_topic: $("yt-topic").value.trim(), hook: $("hook").value, chapters: $("chapters").value,
      chapter_names: $("chapter_names").value, transition_style: $("transition_style").value, captions: $("captions").value,
      caption_size: +$("caption_size").value, lang: $("lang").value, music: $("music").value, music_genre: $("music_genre").value,
      music_change: $("music_change").value, music_volume: +$("music_volume").value,
      original_audio: $("original_audio").value === "auto" ? "auto" : +$("original_audio").value, sfx: $("sfx").checked,
      outro_text: $("outro_text").value.trim(), endscreen: +$("endscreen").value, focus: $("focus").value, order: $("order").value,
      intro: $("intro").checked && picks.intro_style !== "none", outro: $("outro").checked,
    };
    Object.assign(o, picks);
    ["letterbox", "grain", "date_stamp", "collage", "timelapse", "slow_motion", "stickers", "transition_fx", "caption_variety"].forEach((k) => (o[k] = $(k).value));
    return o;
  }
  function restore(o) {
    if (!o) return;
    style = o.style || "auto";
    renderStyles();
    const set = (id, v) => { if ($(id) && v !== undefined && v !== null) $(id).value = v; };
    set("aspect", o.aspect); set("title", o.title); $("shoot_date").value = o.date || ""; set("quality", o.quality); set("request", o.request);
    set("yt-topic", o.youtube_topic); set("hook", o.hook); set("chapters", o.chapters);
    set("chapter_names", (o.chapter_names || []).join(", ")); set("transition_style", o.transition_style);
    set("captions", o.captions); set("lang", o.lang); set("music", o.music); set("music_genre", o.music_genre);
    set("music_change", o.music_change); set("outro_text", o.outro_text); set("focus", o.focus); set("order", o.order);
    set("endscreen", String(o.endscreen || 0));
    set("pace", String(o.pace || 1));
    if (o.caption_size) { $("caption_size").value = o.caption_size; $("cs-out").textContent = Math.round(o.caption_size * 100) + "%"; }
    if (o.music_volume != null) { $("music_volume").value = o.music_volume; $("mv-out").textContent = Math.round(o.music_volume * 100) + "%"; }
    set("original_audio", o.original_audio == null ? "auto" : String(o.original_audio));
    const d = o.duration;
    if (!d) set("duration", "auto");
    else if ([...$("duration").options].some((x) => x.value === String(d))) set("duration", String(d));
    else { set("duration", "custom"); $("dur-min").value = Math.floor(d / 60); $("dur-sec").value = Math.round(d % 60); }
    $("dur-custom").classList.toggle("hidden", $("duration").value !== "custom");
    $("yt-on").checked = o.youtube !== false; $("sfx").checked = o.sfx !== false;
    $("intro").checked = o.intro !== false; $("outro").checked = o.outro !== false;
    ["letterbox", "grain", "date_stamp", "collage", "timelapse", "slow_motion", "stickers", "transition_fx", "caption_variety"].forEach((k) => set(k, o[k] === true ? "on" : o[k] === false ? "off" : "auto"));
    for (const k of Object.keys(picks)) {
      picks[k] = o[k] || "auto";
      if (k === "intro_style" && o.intro === false) picks[k] = "none";
    }
    document.querySelectorAll(".picker").forEach((el) => {
      const key = { "pick-intro": "intro_style", "pick-chapter": "chapter_style", "pick-caption": "caption_style", "pick-look": "look", "pick-outro": "outro_style" }[el.id];
      el.querySelectorAll(".pick").forEach((b) => b.classList.toggle("sel", b.dataset.v === picks[key]));
    });
    topicTouched = !!o.youtube_topic;
    summarize();
    interpret();
  }

  $("go").addEventListener("click", async () => {
    $("err").classList.add("hidden");
    const opts = collect();
    $("go").disabled = true;
    try {
      if (remixFrom) {
        const data = await api(`/api/jobs/${remixFrom}/remix`, { json: opts });
        jobId = data.id;
        showProgress();
        return;
      }
      let uploadId = null;
      if (entries.length) {
        $("up-bar").classList.remove("hidden");
        $("up-note").classList.remove("hidden");
        $("up-note").textContent = "끌어다 놓은 파일을 작업 폴더로 복사하는 중입니다. 다음부터는 [📁 폴더 선택]을 쓰면 이 과정 없이 바로 시작해요.";
        uploadId = await uploadEntries((p, nDone, n, cur, total) => {
          $("go").textContent = `파일 올리는 중 ${Math.floor(p * 100)}% · ${nDone}/${n}개 · ${fmtBytes(cur)} / ${fmtBytes(total)}`;
          $("up-bar").firstElementChild.style.width = (p * 100).toFixed(1) + "%";
        });
      }
      $("go").textContent = "작업 준비 중...";
      const data = await api("/api/jobs", { json: { options: opts, local: locals.flatMap((x) => x.paths || [x.path]), upload: uploadId } });
      jobId = data.id;
      showProgress();
    } catch (e) {
      $("err").textContent = e.message;
      $("err").classList.remove("hidden");
    } finally {
      $("go").textContent = "AI로 영상 만들기";
      $("up-bar").classList.add("hidden");
      $("up-note").classList.add("hidden");
      updateGo();
    }
  });

  // ------------------------------------------------------------------ progress & result
  function showSection(id) {
    ["create", "progress", "result"].forEach((s) => $(s).classList.toggle("hidden", s !== id));
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
  function showProgress() {
    showSection("progress");
    $("stages").innerHTML = STAGES.map(([k, t]) => `<li data-k="${k}">${t}</li>`).join("");
    clearInterval(timer);
    timer = setInterval(poll, 800);
    poll();
  }
  async function poll() {
    if (!jobId) return;
    let j;
    try { j = await api(`/api/jobs/${jobId}`); } catch { return; }
    const pct = Math.round((j.progress || 0) * 100);
    $("p-bar").style.width = pct + "%";
    $("p-pct").textContent = pct + "%";
    $("p-msg").textContent = j.message || "";
    $("p-time").textContent = j.elapsed ? `경과 ${fmt(j.elapsed)}` : "";
    $("p-eta").textContent = j.eta != null ? `남은 시간 약 ${fmt(j.eta)}` : "";
    let passed = true;
    document.querySelectorAll("#stages li").forEach((li) => {
      const now = li.dataset.k === j.stage;
      if (now) passed = false;
      li.className = now ? "now" : passed && j.stage ? "done" : "";
    });
    if (j.status === "queued") $("p-msg").textContent = "앞 작업이 끝나기를 기다리는 중...";
    if (j.status === "done") { clearInterval(timer); showResult(j); loadHistory(); }
    if (j.status === "error" || j.status === "cancelled") {
      clearInterval(timer);
      showSection("create");
      $("err").textContent = j.status === "error" ? "오류: " + j.error : "취소되었습니다.";
      $("err").classList.remove("hidden");
      loadHistory();
    }
  }
  function copyText(text, btn) {
    const done = () => { if (btn) { const t = btn.textContent; btn.textContent = "복사됨"; setTimeout(() => (btn.textContent = t), 1300); } };
    if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(done).catch(() => { });
    else {
      const ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta); ta.select();
      document.execCommand("copy"); ta.remove(); done();
    }
  }
  function renderCaptions(caps) {
    const label = { title: "제목", hook: "오프닝", chapter: "챕터", story: "자막", speech: "말자막", outro: "엔딩" };
    $("cap-edit").classList.toggle("hidden", !caps.length);
    $("cap-list").innerHTML = caps.map((c) => `<label class="cap-row"><span class="muted">${mmss(c.start)} · ${label[c.kind] || c.kind}</span>
      <input type="text" maxlength="120" data-key="${esc(c.key)}" data-orig="${esc(c.text)}" value="${esc(c.text)}"></label>`).join("");
  }
  $("cap-apply").addEventListener("click", async () => {
    if (!lastJob) return;
    const edits = {};
    $("cap-list").querySelectorAll("input").forEach((i) => { if (i.value.trim() !== i.dataset.orig) edits[i.dataset.key] = i.value.trim(); });
    if (!Object.keys(edits).length) { alert("바뀐 자막이 없습니다."); return; }
    try {
      $("player").pause();
      const data = await api(`/api/jobs/${lastJob.id}/remix`, { json: Object.assign({}, lastJob.options, { caption_edits: edits, same_edit: true }) });
      jobId = data.id;
      showProgress();
    } catch (e) { alert(e.message); }
  });
  function showResult(j) {
    lastJob = j;
    jobId = j.id;
    showSection("result");
    const r = j.result;
    const url = (k, dl) => `/api/jobs/${j.id}/files/${k}${dl ? "?download=1" : ""}`;
    $("r-title").textContent = r.title || "완성!";
    renderCaptions(r.captions || []);
    const st = info.options.styles.find((s) => s.value === r.style);
    $("r-meta").textContent = `${fmt(r.duration)} · ${st ? st.label : r.style} · 음악 ${r.music}` +
      (r.stats && r.stats.songs > 1 ? ` (${r.stats.songs}곡)` : "") + ` · ${r.ai === "claude" ? "Claude AI 연출" : "오프라인 AI 연출"} · 작업 ${fmt(r.stats && r.stats.seconds)}`;
    $("player").src = url("video");
    $("dl-video").href = url("video", true);
    const f = r.files || {};
    $("dl-srt").classList.toggle("hidden", !f.srt);
    if (f.srt) $("dl-srt").href = url("srt", true);
    $("dl-yt").classList.toggle("hidden", !f.youtube);
    if (f.youtube) $("dl-yt").href = url("youtube", true);
    const thumbs = ["thumbnail", "thumbnail_2", "thumbnail_3"].filter((k) => f[k]);
    $("thumbs").innerHTML = thumbs.map((k, i) => `<a class="thumb-card" href="${url(k, true)}" title="다운로드"><img src="${url(k)}" alt=""><span>썸네일 ${i + 1} 받기</span></a>`).join("");
    const req = r.request || {};
    $("r-request").innerHTML = (req.notes || []).map((n) => `<span class="tag">✓ ${esc(n)}</span>`).join("") +
      ((req.unknown || []).length ? `<div class="unknown">반영 못 한 요청: ${req.unknown.map(esc).join(", ")}</div>` : "");
    $("r-notes").innerHTML = (r.notes || []).map((n) => `<li>${esc(n)}</li>`).join("");
    $("r-chapters").innerHTML = (r.chapters || []).length ? `<div class="muted small-text">챕터</div><ul class="bullets">` +
      r.chapters.map((c) => `<li>${mmss(c.start)} · ${esc(c.title)} <span class="muted">${esc(c.sub || "")}</span></li>`).join("") + "</ul>" : "";
    $("r-learned").innerHTML = (r.learned || []).length ? `<div class="muted small-text">참고한 유튜브 인기 영상</div><ul class="bullets">` +
      r.learned.map((l) => `<li>${esc(l)}</li>`).join("") + "</ul>" : "";
    const pkg = r.package || {};
    $("r-titles").innerHTML = (pkg.titles || [r.title]).map((t) => `<li><button type="button" class="title-copy">${esc(t)}</button></li>`).join("");
    $("r-titles").querySelectorAll(".title-copy").forEach((b) => b.addEventListener("click", () => copyText(b.textContent, b)));
    $("r-desc").value = pkg.description || r.youtube_text || "";
    $("r-tags").value = (pkg.tags || []).join(", ");
  }
  document.querySelectorAll(".copy").forEach((b) => b.addEventListener("click", () => copyText($(b.dataset.target).value, b)));

  $("cancel").addEventListener("click", async () => { if (jobId) await api(`/api/jobs/${jobId}/cancel`, { method: "POST" }); });
  $("again").addEventListener("click", () => {
    $("player").pause();
    remixFrom = null;
    $("remix-banner").classList.add("hidden");
    $("upload-area").classList.remove("hidden");
    showSection("create");
    updateGo();
  });
  $("remake").addEventListener("click", () => {
    $("player").pause();
    if (!lastJob) return;
    remixFrom = lastJob.id;
    restore(lastJob.options);
    $("remix-text").textContent = `이전 영상의 사진·영상 ${lastJob.n_files || ""}개로 다시 만듭니다. 요청사항이나 설정을 바꾸고 [AI로 영상 만들기]를 누르세요.`;
    $("remix-banner").classList.remove("hidden");
    $("upload-area").classList.add("hidden");
    showSection("create");
    updateGo();
    $("request").focus();
  });
  $("remix-new").onclick = () => {
    remixFrom = null;
    $("remix-banner").classList.add("hidden");
    $("upload-area").classList.remove("hidden");
    updateGo();
  };

  async function loadHistory() {
    try {
      const jobs = await api("/api/jobs");
      $("history").classList.toggle("hidden", !jobs.length);
      const label = { queued: "대기", running: "진행 중", done: "완료", error: "오류", cancelled: "취소" };
      $("history-list").innerHTML = jobs.map((j) => `<li data-id="${j.id}" class="${j.status}">
        <span class="h-title">${esc(j.title || (j.options && j.options.request) || "영상")}</span>
        <span class="muted">${new Date(j.created * 1000).toLocaleString()} · ${label[j.status] || j.status}${j.result && j.result.duration ? " · " + fmt(j.result.duration) : ""}
        ${j.status === "queued" || j.status === "running" ? "" : '<button type="button" class="btn small ghost h-del" title="이 작업의 파일을 지웁니다">삭제</button>'}</span></li>`).join("");
      $("history-list").querySelectorAll(".h-del").forEach((b) => b.addEventListener("click", async (e) => {
        e.stopPropagation();
        const id = b.closest("li").dataset.id;
        if (!confirm("이 영상과 올린 파일을 지울까요? (내려받은 파일은 그대로 남습니다)")) return;
        try { await api(`/api/jobs/${id}`, { method: "DELETE" }); } catch (err) { alert(err.message); }
        loadHistory();
      }));
      $("history-list").querySelectorAll("li").forEach((li) => li.addEventListener("click", async () => {
        const j = await api(`/api/jobs/${li.dataset.id}`);
        if (j.status === "done") showResult(j);
        else if (j.status === "running" || j.status === "queued") { jobId = j.id; showProgress(); }
      }));
    } catch (e) { console.warn(e); }
  }

  loadInfo().catch((e) => { $("err").textContent = "초기화 실패: " + e.message; $("err").classList.remove("hidden"); });
})();
