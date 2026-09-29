/* JJ AI 영상 - mobile app (PWA). No build step, no external libraries. */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const IMG_RE = /\.(jpe?g|png|webp|bmp|gif|tiff?|heic|heif|avif)$/i;
  const VID_RE = /\.(mp4|mov|m4v|mkv|webm|avi|mts|m2ts|3gp|wmv|flv|mpe?g|ts)$/i;
  const STYLES = [
    { v: "auto", name: "AI 추천", desc: "사진을 보고 AI가 골라요", sw: "AI" },
    { v: "viral", name: "예능 · 챌린지", desc: "빠른 컷 · 큰 자막 · 효과음", sw: "WOW" },
    { v: "vlog", name: "브이로그", desc: "경쾌한 팝 · 손글씨 자막", sw: "VLOG" },
    { v: "cinematic", name: "시네마틱", desc: "영화 같은 색감과 음악", sw: "FILM" },
    { v: "memories", name: "추억 · 가족", desc: "따뜻한 톤 · 피아노", sw: "추억" },
    { v: "shorts", name: "쇼츠 스타일", desc: "1초 훅 · 초고속 컷", sw: "SHORTS" },
    { v: "lofi", name: "감성 로파이", desc: "필름 느낌 · 잔잔한 비트", sw: "LOFI" },
  ];
  const STYLE_NAME = Object.fromEntries(STYLES.map((s) => [s.v, s.name]));
  const STAGES = [["ingest", "불러오기"], ["analyze", "장면 분석"], ["speech", "음성 인식"], ["plan", "AI 연출"],
    ["music", "AI 작곡"], ["edit", "편집"], ["render", "렌더링"], ["audio", "사운드"], ["finish", "마무리"]];
  const VIEW_TITLE = { create: "영상 만들기", progress: "만드는 중", videos: "내 영상", detail: "내 영상", settings: "설정" };
  const DEFAULT_OPTS = { aspect: "9:16", style: "auto", duration: "auto", music: "auto", genre: "auto", captions: true,
    intro: true, outro: true, sfx: true, fast: false, shrink: true };

  const S = {
    me: null, info: {}, sel: [], music: null, opts: loadOpts(), view: "create", job: null, jobs: [],
    poll: null, listPoll: null, installEvt: null, uploading: false, xhrs: new Set(), cancelUpload: false,
    shareBlob: null, sheetStyle: "auto", sheetAspect: "9:16", sheetJob: null, wake: null,
  };

  // ------------------------------------------------------------------ utils
  function loadOpts() {
    try { return Object.assign({}, DEFAULT_OPTS, JSON.parse(localStorage.getItem("aivideo.opts") || "{}")); }
    catch { return Object.assign({}, DEFAULT_OPTS); }
  }
  function saveOpts() { try { localStorage.setItem("aivideo.opts", JSON.stringify(S.opts)); } catch { /* private mode */ } }
  function toast(msg, ms = 2600) {
    const t = $("toast");
    t.textContent = msg;
    t.classList.remove("hidden");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => t.classList.add("hidden"), ms);
  }
  const mb = (b) => (b >= 1024 ** 3 ? (b / 1024 ** 3).toFixed(1) + "GB" : Math.max(0.1, b / 1024 ** 2).toFixed(1) + "MB");
  const fmtDur = (s) => { s = Math.max(0, Math.round(s || 0)); const m = Math.floor(s / 60); return m ? `${m}분 ${s % 60}초` : `${s}초`; };
  function when(ts) {
    const d = (Date.now() / 1000 - ts);
    if (d < 60) return "방금";
    if (d < 3600) return `${Math.floor(d / 60)}분 전`;
    if (d < 86400) return `${Math.floor(d / 3600)}시간 전`;
    const t = new Date(ts * 1000);
    return `${t.getMonth() + 1}월 ${t.getDate()}일`;
  }
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  async function api(path, { method = "GET", body } = {}) {
    const opt = { method, credentials: "same-origin", headers: { "X-Requested-With": "aivideo" } };
    if (body !== undefined) { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
    let r;
    try { r = await fetch(path, opt); } catch { throw new Error("서버에 연결할 수 없어요. 인터넷 연결을 확인해 주세요."); }
    let data = null;
    try { data = await r.json(); } catch { /* not json */ }
    if (r.status === 401 && data && data.login) { showLogin(); throw new Error(data.error); }
    if (!r.ok) throw new Error((data && data.error) || `오류가 발생했어요 (${r.status})`);
    return data;
  }

  // ------------------------------------------------------------------ boot & auth
  async function boot() {
    try { S.info = await api("/api/me"); } catch (e) { S.info = {}; }
    $("boot").classList.add("hidden");
    if (S.info.user) { S.me = S.info.user; showApp(); } else { showLogin(); }
    if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});
  }

  function showLogin() {
    stopPolling();
    $("app").classList.add("hidden");
    $("v-login").classList.remove("hidden");
    $("to-signup").classList.toggle("hidden", !S.info.signup);
  }

  $("f-login").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = e.target;
    const btn = f.querySelector("button[type=submit]");
    btn.disabled = true;
    try {
      const r = await api("/api/login", { method: "POST", body: { username: f.username.value.trim(), password: f.password.value, remember: f.remember.checked } });
      S.me = r.user;
      f.password.value = "";
      S.info = await api("/api/me");
      showApp();
    } catch (err) { toast(err.message); } finally { btn.disabled = false; }
  });
  $("to-signup").addEventListener("click", () => { $("f-login").classList.add("hidden"); $("to-signup").classList.add("hidden"); $("f-signup").classList.remove("hidden"); });
  $("to-login").addEventListener("click", () => { $("f-signup").classList.add("hidden"); $("f-login").classList.remove("hidden"); $("to-signup").classList.toggle("hidden", !S.info.signup); });
  $("f-signup").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = e.target;
    try {
      const r = await api("/api/signup", { method: "POST", body: { code: f.code.value.trim(), username: f.username.value.trim(), password: f.password.value } });
      S.me = r.user;
      S.info = await api("/api/me");
      showApp();
    } catch (err) { toast(err.message); }
  });

  function showApp() {
    $("v-login").classList.add("hidden");
    $("app").classList.remove("hidden");
    renderStyles($("styles"), S.opts.style, (v) => { S.opts.style = v; saveOpts(); });
    applyOptsToUI();
    renderSelection();
    handleSharedFiles();
    go(S.view === "progress" ? "create" : S.view);
    refreshList(true);
  }

  // ------------------------------------------------------------------ navigation
  function go(view) {
    if (S.uploading && view !== "progress") { toast("올리는 중에는 다른 화면으로 갈 수 없어요"); return; }
    S.view = view;
    ["create", "progress", "videos", "detail", "settings"].forEach((v) => $("v-" + v).classList.toggle("hidden", v !== view));
    $("top-title").textContent = VIEW_TITLE[view] || "";
    document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("on", b.dataset.go === view || (view === "detail" && b.dataset.go === "videos") || (view === "progress" && b.dataset.go === "create")));
    $("cta").classList.toggle("hidden", view !== "create");
    if (view === "videos") refreshList(true);
    if (view === "settings") renderSettings();
    if (view !== "detail" && view !== "progress") stopJobPoll();
    window.scrollTo(0, 0);
  }
  document.addEventListener("click", (e) => {
    const b = e.target.closest("[data-go]");
    if (b) go(b.dataset.go);
  });

  // ------------------------------------------------------------------ options UI
  function renderStyles(box, current, onPick) {
    box.innerHTML = STYLES.map((s) => `<button type="button" data-v="${s.v}" class="${s.v === current ? "sel" : ""}">
      <div class="sw sw-${s.v}">${esc(s.sw)}</div><div class="lb"><b>${esc(s.name)}</b><small>${esc(s.desc)}</small></div></button>`).join("");
    box.onclick = (e) => {
      const b = e.target.closest("button[data-v]");
      if (!b) return;
      box.querySelectorAll("button").forEach((x) => x.classList.toggle("sel", x === b));
      onPick(b.dataset.v);
    };
  }
  function bindChips(id, key, after) {
    const box = $(id);
    box.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-v]");
      if (!b) return;
      box.querySelectorAll("button").forEach((x) => x.classList.toggle("sel", x === b));
      S.opts[key] = b.dataset.v;
      saveOpts();
      if (after) after();
    });
  }
  function setChips(id, v) { $(id).querySelectorAll("button").forEach((x) => x.classList.toggle("sel", x.dataset.v === String(v))); }
  bindChips("aspect", "aspect");
  bindChips("duration", "duration");
  bindChips("music", "music", () => updateMusicUI());
  $("genre").addEventListener("change", () => { S.opts.genre = $("genre").value; saveOpts(); });
  const TOGGLES = { "t-captions": "captions", "t-intro": "intro", "t-outro": "outro", "t-sfx": "sfx", "t-fast": "fast", "t-shrink": "shrink" };
  Object.entries(TOGGLES).forEach(([id, key]) => $(id).addEventListener("change", () => { S.opts[key] = $(id).checked; saveOpts(); }));
  function applyOptsToUI() {
    setChips("aspect", S.opts.aspect);
    setChips("duration", S.opts.duration);
    setChips("music", S.opts.music);
    $("genre").value = S.opts.genre;
    Object.entries(TOGGLES).forEach(([id, key]) => { $(id).checked = !!S.opts[key]; });
    updateMusicUI();
  }
  function updateMusicUI() {
    const file = S.opts.music === "file";
    $("music-pick").classList.toggle("hidden", !file);
    $("genre").classList.toggle("hidden", S.opts.music !== "auto");
    $("music-name").textContent = file ? (S.music ? `선택한 음악: ${S.music.name}` : "음악 파일을 골라 주세요") : "";
  }
  $("music-file").addEventListener("change", (e) => {
    const f = e.target.files[0];
    if (f) { S.music = f; updateMusicUI(); }
    e.target.value = "";
  });

  // ------------------------------------------------------------------ selection
  let selSeq = 0;
  function addFiles(list) {
    const max = (S.info.limits && S.info.limits.max_files) || 200;
    let skipped = 0;
    for (const f of list) {
      const isVid = (f.type || "").startsWith("video/") || VID_RE.test(f.name);
      const isImg = !isVid && ((f.type || "").startsWith("image/") || IMG_RE.test(f.name));
      if (!isVid && !isImg) { skipped++; continue; }
      if (S.sel.some((x) => x.file.name === f.name && x.file.size === f.size && x.file.lastModified === f.lastModified)) continue;
      if (S.sel.length >= max) { toast(`한 번에 최대 ${max}개까지 올릴 수 있어요`); break; }
      S.sel.push({ id: ++selSeq, file: f, kind: isVid ? "video" : "image", url: URL.createObjectURL(f), state: "" });
    }
    if (skipped) toast("사진·영상이 아닌 파일은 빼고 담았어요");
    renderSelection();
  }
  function renderSelection() {
    const grid = $("sel-grid");
    grid.innerHTML = "";
    let imgs = 0, vids = 0, bytes = 0;
    for (const it of S.sel) {
      bytes += it.file.size;
      it.kind === "video" ? vids++ : imgs++;
      const tile = document.createElement("div");
      tile.className = "tile" + (it.state ? " state-" + it.state : "");
      tile.dataset.id = it.id;
      if (it.kind === "video") {
        const v = document.createElement("video");
        v.muted = true; v.playsInline = true; v.preload = "metadata"; v.src = it.url + "#t=0.1";
        tile.appendChild(v);
        tile.insertAdjacentHTML("beforeend", '<span class="badge">영상</span>');
      } else if (/\.(heic|heif)$/i.test(it.file.name)) {
        tile.insertAdjacentHTML("beforeend", `<span class="name">${esc(it.file.name)}</span>`);
      } else {
        const im = document.createElement("img");
        im.loading = "lazy"; im.decoding = "async"; im.src = it.url; im.alt = "";
        tile.appendChild(im);
      }
      if (!S.uploading) {
        const x = document.createElement("button");
        x.className = "x"; x.type = "button"; x.textContent = "✕"; x.setAttribute("aria-label", "빼기");
        x.addEventListener("click", () => removeSel(it.id));
        tile.appendChild(x);
      }
      grid.appendChild(tile);
    }
    const has = S.sel.length > 0;
    $("picker").classList.toggle("hidden", has);
    $("add-more").classList.toggle("hidden", !has);
    $("sel-summary").classList.toggle("hidden", !has);
    $("sel-summary").innerHTML = has ? `<span>사진 ${imgs} · 영상 ${vids} · ${mb(bytes)}</span><button type="button" id="clear-sel">모두 빼기</button>` : "";
    const clr = $("clear-sel");
    if (clr) clr.addEventListener("click", () => { S.sel.forEach((x) => URL.revokeObjectURL(x.url)); S.sel = []; renderSelection(); });
    $("go").disabled = !has;
    $("go").textContent = has ? `영상 만들기 (${S.sel.length}개)` : "사진·영상을 골라 주세요";
  }
  function removeSel(id) {
    const i = S.sel.findIndex((x) => x.id === id);
    if (i >= 0) { URL.revokeObjectURL(S.sel[i].url); S.sel.splice(i, 1); }
    renderSelection();
  }
  $("pick").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
  $("pick-more").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });

  async function handleSharedFiles() {
    const n = new URLSearchParams(location.search).get("shared");
    if (!n || !("caches" in window)) return;
    try {
      const cache = await caches.open("share-target");
      const keys = await cache.keys();
      const files = [];
      for (const req of keys) {
        const res = await cache.match(req);
        const blob = await res.blob();
        const name = decodeURIComponent(res.headers.get("X-File-Name") || "shared");
        files.push(new File([blob], name, { type: blob.type, lastModified: Number(res.headers.get("X-Last-Modified")) || Date.now() }));
        await cache.delete(req);
      }
      history.replaceState(null, "", "/");
      if (files.length) { addFiles(files); toast(`공유한 파일 ${files.length}개를 담았어요`); }
    } catch { /* ignore */ }
  }

  // ------------------------------------------------------------------ photo preparation
  async function exifDate(file) {
    try {
      const buf = await file.slice(0, 256 * 1024).arrayBuffer();
      const v = new DataView(buf);
      if (v.getUint16(0) !== 0xffd8) return null;
      let off = 2;
      while (off + 4 < v.byteLength) {
        const marker = v.getUint16(off);
        const len = v.getUint16(off + 2);
        if (marker === 0xffe1 && v.getUint32(off + 4) === 0x45786966) {
          const t = off + 10;
          const le = v.getUint16(t) === 0x4949;
          const u16 = (p) => v.getUint16(t + p, le);
          const u32 = (p) => v.getUint32(t + p, le);
          const readAscii = (p, n) => { let s = ""; for (let i = 0; i < n; i++) { const c = v.getUint8(t + p + i); if (!c) break; s += String.fromCharCode(c); } return s; };
          const scan = (ifd, want) => {
            const n = u16(ifd);
            for (let i = 0; i < n; i++) {
              const e = ifd + 2 + i * 12;
              if (u16(e) === want) return e;
            }
            return -1;
          };
          const ifd0 = u32(4);
          let date = null;
          const exifPtr = scan(ifd0, 0x8769);
          if (exifPtr >= 0) {
            const e = scan(u32(exifPtr + 8), 0x9003);
            if (e >= 0) date = readAscii(u32(e + 8), 19);
          }
          if (!date) { const e = scan(ifd0, 0x0132); if (e >= 0) date = readAscii(u32(e + 8), 19); }
          const m = date && date.match(/^(\d{4}):(\d\d):(\d\d) (\d\d):(\d\d):(\d\d)/);
          return m ? new Date(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]).getTime() : null;
        }
        if ((marker & 0xff00) !== 0xff00) break;
        off += 2 + len;
      }
    } catch { /* not a JPEG / truncated */ }
    return null;
  }

  async function prepare(it) {
    const f = it.file;
    const taken = (await exifDate(f)) || f.lastModified || null;
    const plain = { blob: f, name: f.name, taken };
    if (it.kind !== "image" || !S.opts.shrink || !/^image\/(jpeg|png|webp)$/.test(f.type)) return plain;
    try {
      const img = new Image();
      img.decoding = "async";
      img.src = it.url;
      await img.decode();
      const max = 3072;
      const s = Math.min(1, max / Math.max(img.naturalWidth, img.naturalHeight));
      if (s >= 1 && f.size < 3.5 * 1024 * 1024) return plain;
      const c = document.createElement("canvas");
      c.width = Math.round(img.naturalWidth * s);
      c.height = Math.round(img.naturalHeight * s);
      const ctx = c.getContext("2d");
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(img, 0, 0, c.width, c.height);
      const blob = await new Promise((res) => c.toBlob(res, "image/jpeg", 0.88));
      c.width = c.height = 0;
      if (!blob || blob.size >= f.size) return plain;
      return { blob, name: f.name.replace(/\.[^.]+$/, "") + ".jpg", taken };
    } catch { return plain; }
  }

  // ------------------------------------------------------------------ upload
  function uploadOnce(jobId, blob, name, taken, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      S.xhrs.add(xhr);
      xhr.open("POST", `/api/jobs/${jobId}/files`);
      xhr.setRequestHeader("X-Requested-With", "aivideo");
      xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded); };
      xhr.onload = () => {
        S.xhrs.delete(xhr);
        let data = null;
        try { data = JSON.parse(xhr.responseText); } catch { /* ignore */ }
        if (xhr.status >= 200 && xhr.status < 300) resolve(data);
        else { const err = new Error((data && data.error) || `올리기 실패 (${xhr.status})`); err.status = xhr.status; reject(err); }
      };
      xhr.onerror = () => { S.xhrs.delete(xhr); const err = new Error("네트워크 오류"); err.status = 0; reject(err); };
      xhr.onabort = () => { S.xhrs.delete(xhr); const err = new Error("취소됨"); err.status = -1; reject(err); };
      const fd = new FormData();
      fd.append("file", blob, name);
      if (taken) fd.append("taken", String(taken));
      xhr.send(fd);
    });
  }
  async function upload(jobId, blob, name, taken, onProgress) {
    for (let attempt = 0; ; attempt++) {
      try { return await uploadOnce(jobId, blob, name, taken, onProgress); }
      catch (err) {
        if (S.cancelUpload || err.status === -1) throw err;
        const retryable = err.status === 0 || err.status >= 500;
        if (!retryable || attempt >= 4) throw err;
        onProgress(0);
        await sleep([1000, 2500, 5000, 9000][attempt]);
      }
    }
  }

  async function keepAwake(on) {
    try {
      if (on && "wakeLock" in navigator) S.wake = await navigator.wakeLock.request("screen");
      if (!on && S.wake) { await S.wake.release(); S.wake = null; }
    } catch { /* not supported */ }
  }
  const leaveGuard = (e) => { e.preventDefault(); e.returnValue = ""; };

  function optionsPayload() {
    const o = S.opts;
    return {
      aspect: o.aspect, style: o.style, duration: o.duration === "auto" ? null : Number(o.duration),
      title: $("title").value.trim(), music: o.music === "file" && !S.music ? "auto" : o.music, genre: o.genre,
      captions: o.captions ? "auto" : "off", intro: o.intro, outro: o.outro, sfx: o.sfx,
      quality: o.fast ? "draft" : "standard", lang: "ko",
    };
  }

  $("go").addEventListener("click", async () => {
    if (!S.sel.length || S.uploading) return;
    if ("Notification" in window && Notification.permission === "default") { try { Notification.requestPermission(); } catch { /* ignore */ } }
    S.uploading = true;
    S.cancelUpload = false;
    showProgress("올리는 중", "사진과 영상을 서버로 보내고 있어요", 0);
    $("p-bg").classList.add("hidden");
    $("p-hint").classList.remove("hidden");
    $("p-stages").innerHTML = "";
    window.addEventListener("beforeunload", leaveGuard);
    keepAwake(true);
    let jobId = null;
    try {
      jobId = (await api("/api/jobs", { method: "POST", body: {} })).id;
      S.job = { id: jobId };
      const items = S.sel.slice();
      if (S.opts.music === "file" && S.music) items.push({ id: -1, file: S.music, kind: "music", url: "" });
      const total = items.reduce((a, it) => a + it.file.size, 0) || 1;
      const sent = new Map();
      let done = 0;
      const tick = () => {
        const b = [...sent.values()].reduce((a, x) => a + x, 0);
        const pct = Math.min(0.99, b / total);
        setRing(pct);
        $("p-msg").textContent = `${done}/${items.length}개 · ${mb(b)} / ${mb(total)}`;
      };
      let next = 0;
      const worker = async () => {
        while (next < items.length && !S.cancelUpload) {
          const it = items[next++];
          const p = await prepare(it);
          const scale = it.file.size / Math.max(1, p.blob.size);
          it.state = "up";
          await upload(jobId, p.blob, p.name, p.taken, (loaded) => { sent.set(it.id, loaded * scale); tick(); });
          sent.set(it.id, it.file.size);
          it.state = "done";
          done++;
          tick();
        }
      };
      await Promise.all([worker(), worker()]);
      if (S.cancelUpload) throw Object.assign(new Error("취소했어요"), { status: -1 });
      setRing(1);
      const job = await api(`/api/jobs/${jobId}/start`, { method: "POST", body: optionsPayload() });
      S.sel.forEach((x) => URL.revokeObjectURL(x.url));
      S.sel = [];
      S.music = null;
      $("title").value = "";
      renderSelection();
      updateMusicUI();
      S.uploading = false;
      window.removeEventListener("beforeunload", leaveGuard);
      keepAwake(false);
      $("p-hint").textContent = "이제 앱을 닫아도 괜찮아요. 서버에서 계속 만들고, '내 영상'에서 확인할 수 있어요.";
      $("p-bg").classList.remove("hidden");
      trackJob(job);
      refreshList(false);
    } catch (err) {
      S.uploading = false;
      window.removeEventListener("beforeunload", leaveGuard);
      keepAwake(false);
      S.xhrs.forEach((x) => x.abort());
      if (jobId) api(`/api/jobs/${jobId}`, { method: "DELETE" }).catch(() => {});
      S.sel.forEach((x) => { x.state = ""; });
      renderSelection();
      go("create");
      if (err.status !== -1) toast(err.message, 4000); else toast("올리기를 취소했어요");
    }
  });

  // ------------------------------------------------------------------ progress
  function setRing(p) {
    const c = 2 * Math.PI * 52;
    $("ring-fg").style.strokeDashoffset = String(c * (1 - Math.max(0, Math.min(1, p))));
    $("p-pct").textContent = Math.round(p * 100) + "%";
  }
  function showProgress(title, msg, p) {
    go("progress");
    $("p-title").textContent = title;
    $("p-msg").textContent = msg;
    $("p-eta").textContent = "";
    setRing(p);
  }
  function renderStages(stage) {
    let passed = !!stage;
    $("p-stages").innerHTML = STAGES.map(([k, t]) => {
      const now = k === stage;
      if (now) passed = false;
      return `<li class="${now ? "now" : passed ? "done" : ""}">${t}</li>`;
    }).join("");
  }
  function trackJob(job) {
    S.job = job;
    stopJobPoll();
    const step = async () => {
      let j;
      try { j = await api(`/api/jobs/${job.id}`); } catch { return; }
      S.job = j;
      if (S.view === "progress") updateProgressView(j);
      if (S.view === "detail" && S.detailId === j.id && !["queued", "running"].includes(j.status)) openDetail(j.id);
      else if (S.view === "detail" && S.detailId === j.id) updateDetailProgress(j);
      if (!["queued", "running"].includes(j.status)) {
        stopJobPoll();
        refreshList(false);
        if (j.status === "done") {
          notifyDone(j);
          if (S.view === "progress") openDetail(j.id);
        } else if (S.view === "progress") {
          toast(j.status === "error" ? (j.error || "만들지 못했어요") : "취소했어요", 4500);
          openDetail(j.id);
        }
      }
    };
    step();
    S.poll = setInterval(step, 1500);
  }
  function stopJobPoll() { if (S.poll) { clearInterval(S.poll); S.poll = null; } }
  function updateProgressView(j) {
    setRing(j.progress || 0);
    $("p-title").textContent = j.status === "queued" ? "순서를 기다리는 중" : "AI가 편집하는 중";
    $("p-msg").textContent = j.status === "queued" ? `대기 ${j.queue_position || 1}번째` : (j.message || "");
    $("p-eta").textContent = j.eta != null ? `남은 시간 약 ${fmtDur(j.eta)}` : (j.elapsed ? `경과 ${fmtDur(j.elapsed)}` : "");
    renderStages(j.stage);
  }
  function notifyDone(j) {
    try { navigator.vibrate && navigator.vibrate([80, 60, 80]); } catch { /* ignore */ }
    toast(`완성! ${j.title || "영상"}`);
    if (document.hidden && "Notification" in window && Notification.permission === "granted") {
      navigator.serviceWorker && navigator.serviceWorker.ready.then((reg) =>
        reg.showNotification("영상이 완성됐어요", { body: j.title || "", icon: "/static/icons/icon-192.png", tag: j.id })).catch(() => {});
    }
  }
  $("p-cancel").addEventListener("click", async () => {
    if (S.uploading) {
      if (!confirm("올리기를 취소할까요?")) return;
      S.cancelUpload = true;
      S.xhrs.forEach((x) => x.abort());
      return;
    }
    if (!S.job || !confirm("영상 만들기를 취소할까요?")) return;
    try { await api(`/api/jobs/${S.job.id}/cancel`, { method: "POST" }); toast("취소하는 중이에요"); } catch (e) { toast(e.message); }
  });
  $("p-bg").addEventListener("click", () => go("videos"));

  // ------------------------------------------------------------------ list
  async function refreshList(show) {
    if (!S.me) return;
    let jobs;
    try { jobs = await api("/api/jobs"); } catch { return; }
    S.jobs = jobs;
    const active = jobs.filter((j) => ["queued", "running"].includes(j.status));
    const badge = $("tab-badge");
    badge.classList.toggle("hidden", !active.length);
    badge.textContent = String(active.length);
    if (S.view === "videos") renderList();
    clearTimeout(S.listPoll);
    if (active.length) S.listPoll = setTimeout(() => refreshList(false), 3000);
  }
  function statusBadge(j) {
    if (j.status === "done") return '<span class="st st-done">완성</span>';
    if (j.status === "running") return `<span class="st st-run">${Math.round(j.progress * 100)}%</span>`;
    if (j.status === "queued") return '<span class="st st-run">대기</span>';
    if (j.status === "cancelled") return '<span class="st st-err">취소</span>';
    return '<span class="st st-err">실패</span>';
  }
  function renderList() {
    const box = $("list");
    $("list-empty").classList.toggle("hidden", S.jobs.length > 0);
    box.innerHTML = S.jobs.map((j) => {
      const th = j.status === "done" && j.files.includes("thumbnail")
        ? `<img loading="lazy" alt="" src="/api/jobs/${esc(j.id)}/file/thumbnail">`
        : (["queued", "running"].includes(j.status) ? `${Math.round(j.progress * 100)}%` : "–");
      const bar = ["queued", "running"].includes(j.status) ? `<div class="bar"><i style="width:${Math.round(j.progress * 100)}%"></i></div>` : "";
      const meta = [when(j.created), j.result && j.result.duration ? fmtDur(j.result.duration) : `${j.media_count}개`,
        STYLE_NAME[(j.result && j.result.style) || (j.options && j.options.style)] || ""].filter(Boolean).join(" · ");
      return `<button type="button" class="item" data-open="${esc(j.id)}"><div class="th">${th}</div>
        <div><b>${esc(j.title || (j.status === "done" ? "AI 영상" : "만드는 중"))}${statusBadge(j)}</b><div class="meta">${esc(meta)}</div>${bar}</div></button>`;
    }).join("");
  }
  $("list").addEventListener("click", (e) => { const b = e.target.closest("[data-open]"); if (b) openDetail(b.dataset.open); });

  // ------------------------------------------------------------------ detail
  async function openDetail(id) {
    S.detailId = id;
    S.shareBlob = null;
    let j;
    try { j = await api(`/api/jobs/${id}`); } catch (e) { toast(e.message); return; }
    if (S.view !== "detail") go("detail");
    const box = $("d-body");
    const base = `/api/jobs/${encodeURIComponent(j.id)}/file`;
    if (j.status === "done") {
      const r = j.result || {};
      const vertical = ["9:16", "4:5"].includes((j.options || {}).aspect) || r.style === "shorts";
      box.innerHTML = `
        <video class="player ${vertical ? "vertical" : ""}" controls playsinline preload="metadata"
          ${j.files.includes("thumbnail") ? `poster="${base}/thumbnail"` : ""} src="${base}/video"></video>
        <h2 style="margin-top:14px">${esc(j.title || "AI 영상")}</h2>
        <p class="muted small">${esc([fmtDur(r.duration), STYLE_NAME[r.style] || r.style, r.music && r.music !== "none" ? "음악 " + r.music : "", r.ai === "claude" ? "Claude AI 연출" : "AI 연출", r.size ? mb(r.size) : ""].filter(Boolean).join(" · "))}</p>
        <div class="actions">
          <button type="button" class="primary full" id="d-share">공유 · 사진첩에 저장</button>
          <a href="${base}/video?download=1" download>영상 다운로드</a>
          ${j.files.includes("thumbnail") ? `<a href="${base}/thumbnail?download=1" download>썸네일 저장</a>` : ""}
          ${j.files.includes("srt") ? `<a href="${base}/srt?download=1" download>자막 파일</a>` : ""}
          <button type="button" id="d-copy">유튜브 설명 복사</button>
          ${j.can_remix ? '<button type="button" class="full" id="d-remix">다른 분위기로 다시 만들기</button>' : ""}
          <button type="button" class="ghost danger full" id="d-del">삭제</button>
        </div>
        <details class="card"><summary class="muted small">유튜브 제목 · 설명 · 태그 보기</summary><textarea id="d-yt" readonly>${esc(r.youtube_text || "")}</textarea></details>`;
      $("d-copy").addEventListener("click", () => copyText(r.youtube_text || ""));
      $("d-share").addEventListener("click", () => shareVideo(j, base));
      prefetchForShare(j, base);
    } else if (["queued", "running"].includes(j.status)) {
      box.innerHTML = `<div class="card center"><h2 style="justify-content:center">${esc(j.title || "만드는 중")}</h2>
        <p class="muted" id="d-msg"></p><div class="bar" style="height:8px;border-radius:4px;background:var(--panel2);overflow:hidden"><i id="d-bar" style="display:block;height:100%;background:var(--accent);width:0"></i></div>
        <p class="muted small" id="d-eta"></p><div class="row"><button type="button" class="ghost danger" id="d-cancel">취소</button></div></div>`;
      $("d-cancel").addEventListener("click", async () => {
        if (!confirm("영상 만들기를 취소할까요?")) return;
        try { await api(`/api/jobs/${j.id}/cancel`, { method: "POST" }); } catch (e) { toast(e.message); }
      });
      updateDetailProgress(j);
      trackJob(j);
    } else {
      box.innerHTML = `<div class="card"><h2>${j.status === "cancelled" ? "취소된 작업" : "만들지 못했어요"}</h2>
        <p class="muted">${esc(j.error || j.message || "")}</p>
        <div class="actions">${j.can_remix ? '<button type="button" class="primary full" id="d-retry">다시 만들기</button><button type="button" class="full" id="d-remix">다른 분위기로 만들기</button>' : ""}
        <button type="button" class="ghost danger full" id="d-del">삭제</button></div></div>`;
      const retry = $("d-retry");
      if (retry) retry.addEventListener("click", () => remix(j, {}));
    }
    const del = $("d-del");
    if (del) del.addEventListener("click", async () => {
      if (!confirm("이 영상을 삭제할까요? 되돌릴 수 없어요.")) return;
      try { await api(`/api/jobs/${j.id}`, { method: "DELETE" }); toast("삭제했어요"); go("videos"); } catch (e) { toast(e.message); }
    });
    const rm = $("d-remix");
    if (rm) rm.addEventListener("click", () => openSheet(j));
  }
  function updateDetailProgress(j) {
    const bar = $("d-bar");
    if (!bar) return;
    bar.style.width = Math.round((j.progress || 0) * 100) + "%";
    $("d-msg").textContent = j.status === "queued" ? `대기 ${j.queue_position || 1}번째` : `${Math.round(j.progress * 100)}% · ${j.message || ""}`;
    $("d-eta").textContent = j.eta != null ? `남은 시간 약 ${fmtDur(j.eta)}` : "";
  }
  async function copyText(t) {
    try { await navigator.clipboard.writeText(t); toast("복사했어요"); }
    catch { const ta = $("d-yt"); if (ta) { ta.closest("details").open = true; ta.select(); document.execCommand("copy"); toast("복사했어요"); } }
  }
  function canShareFiles() {
    try { return !!(navigator.canShare && navigator.canShare({ files: [new File([new Blob()], "x.mp4", { type: "video/mp4" })] })); }
    catch { return false; }
  }
  async function prefetchForShare(j, base) {
    if (!canShareFiles() || !(j.result && j.result.size) || j.result.size > 200 * 1024 * 1024) return;
    try {
      const r = await fetch(`${base}/video`, { credentials: "same-origin" });
      if (!r.ok || S.detailId !== j.id) return;
      const blob = await r.blob();
      if (S.detailId === j.id) S.shareBlob = new File([blob], `${(j.title || "AI영상").replace(/[\\/:*?"<>|]/g, "_")}.mp4`, { type: "video/mp4" });
    } catch { /* fall back to download */ }
  }
  async function shareVideo(j, base) {
    if (S.shareBlob && canShareFiles()) {
      try { await navigator.share({ files: [S.shareBlob], title: j.title || "AI 영상" }); return; }
      catch (e) { if (e && e.name === "AbortError") return; }
    } else if (canShareFiles()) {
      toast("영상을 준비하고 있어요. 잠시 뒤에 다시 눌러 주세요.");
      return;
    }
    const a = document.createElement("a");
    a.href = `${base}/video?download=1`;
    a.download = "";
    document.body.appendChild(a);
    a.click();
    a.remove();
    toast("다운로드를 시작했어요");
  }

  // ------------------------------------------------------------------ remix sheet
  function openSheet(j) {
    S.sheetJob = j;
    S.sheetStyle = "auto";
    S.sheetAspect = (j.options && j.options.aspect) || "9:16";
    renderStyles($("sheet-styles"), S.sheetStyle, (v) => { S.sheetStyle = v; });
    setChips("sheet-aspect", S.sheetAspect);
    $("sheet").classList.remove("hidden");
  }
  $("sheet-aspect").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-v]");
    if (!b) return;
    S.sheetAspect = b.dataset.v;
    setChips("sheet-aspect", S.sheetAspect);
  });
  $("sheet-close").addEventListener("click", () => $("sheet").classList.add("hidden"));
  $("sheet").addEventListener("click", (e) => { if (e.target.id === "sheet") $("sheet").classList.add("hidden"); });
  $("sheet-go").addEventListener("click", () => {
    $("sheet").classList.add("hidden");
    remix(S.sheetJob, { style: S.sheetStyle, aspect: S.sheetAspect, title: "" });
  });
  async function remix(j, changes) {
    try {
      const job = await api(`/api/jobs/${j.id}/remix`, { method: "POST", body: changes });
      toast("새로 만들기 시작했어요");
      showProgress("AI가 편집하는 중", "", 0);
      $("p-hint").textContent = "앱을 닫아도 서버에서 계속 만들어요.";
      $("p-hint").classList.remove("hidden");
      $("p-bg").classList.remove("hidden");
      trackJob(job);
      refreshList(false);
    } catch (e) { toast(e.message, 4000); }
  }

  // ------------------------------------------------------------------ settings
  function renderSettings() {
    $("s-user").textContent = S.me ? S.me.username : "";
    $("s-role").textContent = S.me && S.me.is_admin ? "관리자" : "사용자";
    const lim = S.info.limits || {};
    const f = S.info.features || {};
    $("s-info").innerHTML = [
      `완성된 영상은 ${Math.round(lim.retention_hours || 72)}시간 동안 보관돼요. 필요한 영상은 저장해 두세요.`,
      `올린 원본은 ${Math.round(lim.input_retention_hours || 24)}시간 뒤 지워져요 (그 전까지 '다시 만들기' 가능).`,
      `한 번에 최대 ${lim.max_files || 200}개, ${mb((lim.max_upload_mb || 4096) * 1024 * 1024)}까지 올릴 수 있어요.`,
      `AI 연출: ${f.claude ? "Claude AI 사용 중" : "기본 AI"} · 음성 자막: ${f.whisper ? "사용 가능" : "꺼짐"}`,
    ].map((x) => `<li>${esc(x)}</li>`).join("");
    $("s-version").textContent = `JJ AI 영상 v${S.info.version || ""}`;
    const standalone = window.matchMedia("(display-mode: standalone)").matches || navigator.standalone;
    const ios = /iphone|ipad|ipod/i.test(navigator.userAgent);
    $("install-help").textContent = standalone ? "이미 앱으로 실행 중이에요." :
      ios ? "Safari 아래쪽의 공유 버튼(네모에 화살표)을 누른 뒤 '홈 화면에 추가'를 누르면 앱처럼 쓸 수 있어요." :
        S.installEvt ? "아래 버튼을 누르면 홈 화면에 앱이 설치돼요." : "Chrome 메뉴(⋮)에서 '앱 설치' 또는 '홈 화면에 추가'를 눌러 주세요.";
    $("install-btn2").classList.toggle("hidden", !S.installEvt);
    const admin = !!(S.me && S.me.is_admin);
    $("admin").classList.toggle("hidden", !admin);
    if (admin) loadAdmin();
  }
  $("logout").addEventListener("click", async () => {
    try { await api("/api/logout", { method: "POST" }); } catch { /* ignore */ }
    S.me = null;
    showLogin();
  });
  $("f-password").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = e.target;
    try { await api("/api/password", { method: "POST", body: { current: f.current.value, new: f.new.value } }); f.reset(); toast("비밀번호를 바꿨어요"); }
    catch (err) { toast(err.message); }
  });
  async function loadAdmin() {
    try {
      const [st, users] = await Promise.all([api("/api/admin/status"), api("/api/admin/users")]);
      const jobs = Object.entries(st.jobs || {}).map(([k, v]) => `${({ done: "완성", running: "진행", queued: "대기", error: "실패", cancelled: "취소", uploading: "올리는 중" })[k] || k} ${v}`).join(" · ") || "없음";
      const lc = st.last_cleanup && st.last_cleanup.time ? `${when(st.last_cleanup.time)} (영상 ${st.last_cleanup.jobs_deleted || 0}개, 원본 ${st.last_cleanup.inputs_deleted || 0}개 정리)` : "아직 없음";
      $("a-status").innerHTML = [
        `사용 중인 저장 공간: ${st.storage_used_mb}MB`, `디스크 여유: ${st.disk_free_gb}GB / ${st.disk_total_gb}GB`,
        `작업: ${jobs}`, `사용자 ${st.users}명 · CPU ${st.cpu}코어 · 동시 작업 ${st.concurrent_jobs}개`, `마지막 자동 정리: ${lc}`,
      ].map((x) => `<li>${esc(x)}</li>`).join("");
      $("a-users").innerHTML = users.map((u) => `<div class="user"><span>${esc(u.username)} ${u.is_admin ? '<span class="badge">관리자</span>' : ""}<br><small class="muted">영상 ${u.jobs}개 · ${u.last_login ? "최근 " + when(u.last_login) : "로그인 기록 없음"}</small></span>
        <div><button type="button" data-pw="${u.id}">비번</button>${S.me.username.toLowerCase() === u.username.toLowerCase() ? "" : `<button type="button" class="danger" data-del="${u.id}" data-name="${esc(u.username)}">삭제</button>`}</div></div>`).join("");
    } catch (e) { toast(e.message); }
  }
  $("a-users").addEventListener("click", async (e) => {
    const pw = e.target.closest("[data-pw]");
    const del = e.target.closest("[data-del]");
    try {
      if (pw) {
        const p = prompt("새 비밀번호 (8자 이상)");
        if (!p) return;
        await api(`/api/admin/users/${pw.dataset.pw}/password`, { method: "POST", body: { password: p } });
        toast("비밀번호를 바꿨어요");
      } else if (del) {
        if (!confirm(`${del.dataset.name} 사용자와 영상을 모두 삭제할까요?`)) return;
        await api(`/api/admin/users/${del.dataset.del}`, { method: "DELETE" });
        toast("삭제했어요");
        loadAdmin();
      }
    } catch (err) { toast(err.message); }
  });
  $("f-adduser").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = e.target;
    try {
      await api("/api/admin/users", { method: "POST", body: { username: f.username.value.trim(), password: f.password.value, is_admin: f.is_admin.checked } });
      f.reset();
      toast("사용자를 추가했어요");
      loadAdmin();
    } catch (err) { toast(err.message); }
  });
  $("a-cleanup").addEventListener("click", async () => {
    try { const r = await api("/api/admin/cleanup", { method: "POST" }); toast(`정리 완료 · 여유 공간 ${r.free_gb}GB`); loadAdmin(); }
    catch (e) { toast(e.message); }
  });

  // ------------------------------------------------------------------ install & lifecycle
  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault();
    S.installEvt = e;
    $("install-btn").classList.remove("hidden");
    if (S.view === "settings") renderSettings();
  });
  const install = async () => {
    if (!S.installEvt) return;
    S.installEvt.prompt();
    try { await S.installEvt.userChoice; } catch { /* ignore */ }
    S.installEvt = null;
    $("install-btn").classList.add("hidden");
    $("install-btn2").classList.add("hidden");
  };
  $("install-btn").addEventListener("click", install);
  $("install-btn2").addEventListener("click", install);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden || !S.me) return;
    refreshList(false);
    if (S.view === "detail" && S.detailId && S.job && S.job.id === S.detailId && ["queued", "running"].includes(S.job.status)) trackJob(S.job);
  });
  function stopPolling() { stopJobPoll(); clearTimeout(S.listPoll); }

  boot();
})();
