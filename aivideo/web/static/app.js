(() => {
  const $ = (id) => document.getElementById(id);
  const IMG = /\.(jpe?g|png|webp|bmp|gif|tiff?|heic|heif|avif)$/i;
  const VID = /\.(mp4|mov|m4v|mkv|webm|avi|mts|m2ts|3gp|wmv|flv|mpe?g|ts)$/i;
  const AUD = /\.(mp3|wav|m4a|aac|flac|ogg|opus|wma)$/i;
  const STAGES = [["ingest", "불러오기"], ["analyze", "장면 분석"], ["speech", "음성 인식"], ["plan", "AI 연출"],
    ["music", "AI 작곡"], ["edit", "편집"], ["render", "렌더링"], ["audio", "사운드 믹싱"], ["finish", "마무리"]];
  let files = [];
  let style = "auto";
  let jobId = null;
  let timer = null;

  const fmt = (s) => {
    if (s == null) return "";
    s = Math.max(0, Math.round(s));
    const m = Math.floor(s / 60), r = s % 60;
    return m ? `${m}분 ${r}초` : `${r}초`;
  };

  async function loadInfo() {
    try {
      const info = await (await fetch("/api/info")).json();
      const chips = [
        [info.claude, info.claude ? "Claude AI 연결됨" : "오프라인 AI 모드"],
        [!!info.whisper, info.whisper ? "음성 자막 사용 가능" : "음성 자막: faster-whisper 미설치"],
      ];
      $("status").innerHTML = chips.map(([on, t]) => `<span class="chip ${on ? "on" : ""}"><i></i>${t}</span>`).join("");
      const list = [{ name: "auto", label: "AI 자동 추천", description: "사진·영상을 분석해서 가장 어울리는 스타일을 AI가 고릅니다." }]
        .concat(info.styles);
      $("styles").innerHTML = list.map((s) =>
        `<button type="button" class="style ${s.name === style ? "sel" : ""}" data-name="${s.name}"><b>${s.label}</b><small>${s.description}</small></button>`
      ).join("");
      document.querySelectorAll(".style").forEach((b) => b.addEventListener("click", () => {
        style = b.dataset.name;
        document.querySelectorAll(".style").forEach((x) => x.classList.toggle("sel", x === b));
        if (style === "shorts") $("aspect").value = "9:16";
      }));
    } catch (e) { console.error(e); }
  }

  function addFiles(list) {
    for (const f of list) {
      if (!(IMG.test(f.name) || VID.test(f.name) || AUD.test(f.name) || /^(image|video|audio)\//.test(f.type))) continue;
      if (files.some((x) => x.name === f.name && x.size === f.size)) continue;
      files.push(f);
    }
    render();
  }

  function render() {
    const grid = $("grid");
    grid.innerHTML = "";
    let nImg = 0, nVid = 0, nAud = 0;
    files.forEach((f, i) => {
      const tile = document.createElement("div");
      tile.className = "tile";
      const isAud = AUD.test(f.name) || f.type.startsWith("audio/");
      const isVid = !isAud && (VID.test(f.name) || f.type.startsWith("video/"));
      if (isAud) {
        nAud++;
        tile.classList.add("audio");
        tile.textContent = "배경음악 · " + f.name;
      } else if (isVid) {
        nVid++;
        const v = document.createElement("video");
        v.src = URL.createObjectURL(f) + "#t=0.5";
        v.muted = true; v.preload = "metadata";
        tile.appendChild(v);
        tile.insertAdjacentHTML("beforeend", '<span class="badge">영상</span>');
      } else {
        nImg++;
        if (/\.(heic|heif)$/i.test(f.name)) {
          tile.classList.add("audio");
          tile.textContent = "HEIC 사진 · " + f.name;
        } else {
          const im = document.createElement("img");
          im.loading = "lazy";
          im.src = URL.createObjectURL(f);
          tile.appendChild(im);
        }
      }
      const x = document.createElement("button");
      x.className = "x"; x.type = "button"; x.textContent = "✕"; x.title = "빼기";
      x.onclick = (e) => { e.preventDefault(); files.splice(i, 1); render(); };
      tile.appendChild(x);
      grid.appendChild(tile);
    });
    const sum = $("summary");
    sum.classList.toggle("hidden", files.length === 0);
    sum.textContent = `사진 ${nImg}장 · 영상 ${nVid}개` + (nAud ? ` · 배경음악 ${nAud}개` : "");
    $("go").disabled = nImg + nVid === 0;
    if (nAud && $("music").value === "auto") $("music").value = "file";
  }

  const drop = $("drop");
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => addFiles(e.dataTransfer.files));
  $("file").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });

  $("go").addEventListener("click", async () => {
    $("err").classList.add("hidden");
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f, f.name));
    fd.append("style", style);
    ["aspect", "duration", "music", "genre", "captions", "quality", "title"].forEach((k) => fd.append(k, $(k).value));
    ["intro", "outro", "sfx"].forEach((k) => fd.append(k, $(k).checked ? "1" : "0"));
    $("go").disabled = true;
    $("go").textContent = "업로드 중...";
    try {
      const res = await fetch("/api/jobs", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "업로드 실패");
      jobId = data.id;
      showProgress();
    } catch (e) {
      $("err").textContent = e.message;
      $("err").classList.remove("hidden");
    } finally {
      $("go").disabled = false;
      $("go").textContent = "AI로 영상 만들기";
    }
  });

  function showProgress() {
    $("create").classList.add("hidden");
    $("result").classList.add("hidden");
    $("progress").classList.remove("hidden");
    $("stages").innerHTML = STAGES.map(([k, t]) => `<li data-k="${k}">${t}</li>`).join("");
    clearInterval(timer);
    timer = setInterval(poll, 800);
    poll();
  }

  async function poll() {
    if (!jobId) return;
    let j;
    try { j = await (await fetch(`/api/jobs/${jobId}`)).json(); } catch { return; }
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
    if (j.status === "done") { clearInterval(timer); showResult(j); }
    if (j.status === "error" || j.status === "cancelled") {
      clearInterval(timer);
      $("progress").classList.add("hidden");
      $("create").classList.remove("hidden");
      $("err").textContent = j.status === "error" ? "오류: " + j.error : "취소되었습니다.";
      $("err").classList.remove("hidden");
    }
  }

  function showResult(j) {
    $("progress").classList.add("hidden");
    $("result").classList.remove("hidden");
    const r = j.result;
    const url = (k, dl) => `/api/jobs/${jobId}/files/${k}${dl ? "?download=1" : ""}`;
    $("r-title").textContent = r.title || "완성!";
    $("r-meta").textContent = `${r.duration}초 · 스타일 ${r.style} · 음악 ${r.music} · ${r.ai === "claude" ? "Claude AI 연출" : "오프라인 AI 연출"} · 작업 ${fmt(r.stats && r.stats.seconds)}`;
    $("player").src = url("video");
    $("dl-video").href = url("video", true);
    const f = r.files || {};
    $("dl-thumb").classList.toggle("hidden", !f.thumbnail);
    $("dl-srt").classList.toggle("hidden", !f.srt);
    if (f.thumbnail) { $("dl-thumb").href = url("thumbnail", true); $("thumb").src = url("thumbnail"); }
    if (f.srt) $("dl-srt").href = url("srt", true);
    $("yt").value = r.youtube_text || "";
  }

  $("cancel").addEventListener("click", async () => {
    if (jobId) await fetch(`/api/jobs/${jobId}/cancel`, { method: "POST" });
  });
  $("again").addEventListener("click", () => {
    $("result").classList.add("hidden");
    $("create").classList.remove("hidden");
    $("player").pause();
  });
  $("copy").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText($("yt").value); $("copy").textContent = "복사됨"; }
    catch { $("yt").select(); document.execCommand("copy"); }
    setTimeout(() => ($("copy").textContent = "복사"), 1500);
  });

  loadInfo();
})();
