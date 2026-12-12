(() => {
  const API_BASE = (window.VISION_API_BASE || "").replace(/\/+$/, "");
  const apiUrl = (path) => `${API_BASE}${path}`;
  const IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".webp"];
  const VIDEO_EXTS = [".mp4", ".mkv", ".avi", ".mov"];

  const state = {
    mode: "image",
    file: null,
    viewMode: "annotated",
    conf: 0.25,
    includeAllCoco: false,
    classes: [],
    selectedClassIds: new Set(),
    originalImageEl: null,
    detections: [],
    hoveredDetId: null,
    pollTimer: null,
    charts: { classChart: null, confChart: null, historyChart: null },
  };

  const $ = (id) => document.getElementById(id);

  /* ---------------- Theme Toggle ---------------- */
  function initTheme() {
    const saved = localStorage.getItem("visionai-theme");
    if (saved) document.documentElement.setAttribute("data-theme", saved);

    $("themeToggle").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("visionai-theme", next);
      refreshAnalytics(); // Update chart label colors cleanly
    });

    $("mobileMenuBtn").addEventListener("click", () => {
      $("navLinks").classList.toggle("open");
    });
    document.querySelectorAll("#navLinks a").forEach((a) => {
      a.addEventListener("click", () => $("navLinks").classList.remove("open"));
    });
  }

  /* ---------------- Scroll Reveal & Subtle 3D Tilt ---------------- */
  function initMotion() {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting) e.target.classList.add("visible");
        });
      },
      { threshold: 0.12 }
    );
    document.querySelectorAll(".reveal").forEach((el) => observer.observe(el));

    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    document.querySelectorAll(".tilt-card").forEach((card) => {
      card.addEventListener("pointermove", (e) => {
        const r = card.getBoundingClientRect();
        const px = (e.clientX - r.left) / r.width - 0.5;
        const py = (e.clientY - r.top) / r.height - 0.5;
        card.style.transform = `perspective(900px) rotateX(${(-py * 5).toFixed(2)}deg) rotateY(${(px * 5).toFixed(2)}deg) translateY(-4px)`;
      });
      card.addEventListener("pointerleave", () => {
        card.style.transform = "";
      });
    });
  }

  /* ---------------- Three.js 3D AI Optical Lens Hero ---------------- */
  function initHero3D() {
    const canvas = $("hero3dCanvas");
    if (!canvas || typeof THREE === "undefined") return;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 100);
    camera.position.set(0, 0.25, 6.2);

    const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

    function resize() {
      const parent = canvas.parentElement;
      const w = parent.clientWidth || 460;
      const h = parent.clientHeight || 460;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
    }
    resize();
    window.addEventListener("resize", resize);

    // Sophisticated Soft Cyan & Blue Studio Lighting
    scene.add(new THREE.AmbientLight(0xdbeafe, 0.9));

    const keyLight = new THREE.DirectionalLight(0xffffff, 2.2);
    keyLight.position.set(4, 5, 6);
    scene.add(keyLight);

    const cyanLight = new THREE.PointLight(0x38bdf8, 3.2, 16);
    cyanLight.position.set(-4, 2, 3);
    scene.add(cyanLight);

    const blueLight = new THREE.PointLight(0x2563eb, 2.8, 16);
    blueLight.position.set(4, -3, 2);
    scene.add(blueLight);

    // Master assembly group
    const root = new THREE.Group();
    scene.add(root);

    // Anodized dark aluminum lens barrel
    const metalMat = new THREE.MeshStandardMaterial({
      color: 0x162032,
      metalness: 0.88,
      roughness: 0.26,
    });
    const chromeMat = new THREE.MeshStandardMaterial({
      color: 0xcbd5e1,
      metalness: 0.94,
      roughness: 0.14,
    });
    const blueRingMat = new THREE.MeshStandardMaterial({
      color: 0x2563eb,
      emissive: 0x1d4ed8,
      emissiveIntensity: 0.7,
      metalness: 0.6,
      roughness: 0.2,
    });

    const outerBarrel = new THREE.Mesh(new THREE.CylinderGeometry(1.42, 1.48, 1.35, 64, 1, false), metalMat);
    outerBarrel.rotation.x = Math.PI / 2;
    root.add(outerBarrel);

    const frontBezel = new THREE.Mesh(new THREE.TorusGeometry(1.36, 0.085, 24, 64), chromeMat);
    frontBezel.position.z = 0.68;
    root.add(frontBezel);

    const innerBezel = new THREE.Mesh(new THREE.TorusGeometry(1.16, 0.032, 20, 64), blueRingMat);
    innerBezel.position.z = 0.72;
    root.add(innerBezel);

    // Grip ring notches
    for (let i = 0; i < 42; i++) {
      const a = (i / 42) * Math.PI * 2;
      const notch = new THREE.Mesh(new THREE.BoxGeometry(0.035, 0.035, 0.48), metalMat);
      notch.position.set(Math.cos(a) * 1.44, Math.sin(a) * 1.44, 0.0);
      notch.rotation.z = a;
      root.add(notch);
    }

    // Optical glass dome (front element)
    const glassMat = new THREE.MeshPhysicalMaterial({
      color: 0x7dd3fc,
      metalness: 0.08,
      roughness: 0.05,
      transmission: 0.72,
      transparent: true,
      opacity: 0.86,
      ior: 1.52,
      clearcoat: 1.0,
      clearcoatRoughness: 0.04,
    });
    const lensGlass = new THREE.Mesh(new THREE.SphereGeometry(1.12, 48, 32, 0, Math.PI * 2, 0, Math.PI * 0.42), glassMat);
    lensGlass.rotation.x = Math.PI / 2;
    lensGlass.position.z = 0.14;
    root.add(lensGlass);

    // Inner iris core
    const irisCore = new THREE.Mesh(
      new THREE.CylinderGeometry(0.42, 0.42, 0.25, 32),
      new THREE.MeshStandardMaterial({ color: 0x0ea5e9, emissive: 0x0284c7, emissiveIntensity: 1.2, roughness: 0.18 })
    );
    irisCore.rotation.x = Math.PI / 2;
    irisCore.position.z = 0.56;
    root.add(irisCore);

    // Holographic rotating scanning rings
    const scanRingMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.45,
      wireframe: false,
    });
    const scanRing1 = new THREE.Mesh(new THREE.TorusGeometry(2.05, 0.014, 12, 100), scanRingMat);
    scanRing1.rotation.x = 1.1;
    root.add(scanRing1);

    const scanRing2 = new THREE.Mesh(
      new THREE.TorusGeometry(2.38, 0.008, 10, 100),
      new THREE.MeshBasicMaterial({ color: 0x2563eb, transparent: true, opacity: 0.3 })
    );
    scanRing2.rotation.y = 0.9;
    root.add(scanRing2);

    // Floating translucent geometric glass elements
    const shards = [];
    const shardGeo = new THREE.OctahedronGeometry(0.18, 0);
    const shardMat = new THREE.MeshPhysicalMaterial({
      color: 0xbfdbfe,
      transparent: true,
      opacity: 0.48,
      roughness: 0.1,
      metalness: 0.1,
    });
    for (let i = 0; i < 6; i++) {
      const m = new THREE.Mesh(shardGeo, shardMat);
      const a = (i / 6) * Math.PI * 2;
      m.position.set(Math.cos(a) * 2.55, Math.sin(a) * 1.9, (Math.random() - 0.5) * 1.2);
      m.scale.setScalar(0.7 + Math.random() * 0.7);
      root.add(m);
      shards.push({ mesh: m, baseY: m.position.y, speed: 0.7 + Math.random() * 0.6, phase: i });
    }

    // Subtle particle field
    const pCount = 90;
    const pPos = new Float32Array(pCount * 3);
    for (let i = 0; i < pCount; i++) {
      pPos[i * 3] = (Math.random() - 0.5) * 8;
      pPos[i * 3 + 1] = (Math.random() - 0.5) * 7;
      pPos[i * 3 + 2] = (Math.random() - 0.5) * 5;
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
    const particles = new THREE.Points(
      pGeo,
      new THREE.PointsMaterial({ color: 0x60a5fa, size: 0.04, transparent: true, opacity: 0.5 })
    );
    scene.add(particles);

    let targetX = 0;
    let targetY = 0;
    window.addEventListener("pointermove", (e) => {
      targetX = (e.clientX / window.innerWidth - 0.5) * 0.7;
      targetY = (e.clientY / window.innerHeight - 0.5) * 0.5;
    });

    const clock = new THREE.Clock();
    function animate() {
      const t = clock.getElapsedTime();
      root.rotation.y += (targetX + Math.sin(t * 0.35) * 0.22 - root.rotation.y) * 0.05;
      root.rotation.x += (targetY + Math.cos(t * 0.3) * 0.1 - root.rotation.x) * 0.05;
      root.position.y = Math.sin(t * 0.9) * 0.14;

      scanRing1.rotation.z = t * 0.5;
      scanRing2.rotation.z = -t * 0.35;
      scanRing2.rotation.x = 0.6 + Math.sin(t * 0.4) * 0.25;
      particles.rotation.y = t * 0.03;

      shards.forEach((s) => {
        s.mesh.position.y = s.baseY + Math.sin(t * s.speed + s.phase) * 0.22;
        s.mesh.rotation.x = t * 0.5 + s.phase;
        s.mesh.rotation.y = t * 0.4;
      });

      renderer.render(scene, camera);
      requestAnimationFrame(animate);
    }
    animate();
  }

  /* ---------------- Backend Metadata & Class Filter ---------------- */
  async function loadInfo() {
    try {
      const res = await fetch(apiUrl("/api/info"));
      const info = await res.json();
      state.classes = info.exterior_classes || [];
      state.selectedClassIds = new Set(state.classes.map((c) => c.id));
      $("heroModelBadge").textContent = `${info.model_file} · Ready`;
      $("heroDeviceLabel").textContent = info.device;
      renderClassChips();
    } catch {
      $("heroModelBadge").textContent = "Backend Offline";
      showError("Cannot reach detection backend at /api/info.");
    }
  }

  function renderClassChips() {
    const grid = $("classChipGrid");
    grid.innerHTML = "";
    state.classes.forEach((c) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `c-chip ${state.selectedClassIds.has(c.id) ? "active" : ""}`;
      btn.style.setProperty("--c-color", c.color);
      btn.innerHTML = `<span class="sw"></span>${c.label}`;
      btn.addEventListener("click", () => {
        if (state.selectedClassIds.has(c.id)) {
          if (state.selectedClassIds.size > 1) {
            state.selectedClassIds.delete(c.id);
            btn.classList.remove("active");
          }
        } else {
          state.selectedClassIds.add(c.id);
          btn.classList.add("active");
        }
        $("activeClassCount").textContent = `(${state.selectedClassIds.size} active)`;
      });
      grid.appendChild(btn);
    });
    $("activeClassCount").textContent = `(${state.selectedClassIds.size} active)`;
  }

  /* ---------------- Mode & File Handling ---------------- */
  function setMode(mode) {
    state.mode = mode;
    resetWorkspace();
    document.querySelectorAll(".seg-tab").forEach((t) => {
      const on = t.dataset.mode === mode;
      t.classList.toggle("active", on);
      t.setAttribute("aria-selected", on ? "true" : "false");
    });

    if (mode === "image") {
      $("fileInput").accept = IMAGE_EXTS.join(",");
      $("dropTitle").textContent = "Drop an exterior image to analyze";
      $("dropDesc").textContent = "Drag and drop or browse from your device · JPG, JPEG, PNG, WEBP";
      $("browseBtn").textContent = "Browse Image";
      $("detectBtnLabel").textContent = "Detect Objects";
      $("imagePresetWrap").classList.remove("hidden");
      $("videoPresetWrap").classList.add("hidden");
    } else {
      $("fileInput").accept = VIDEO_EXTS.join(",");
      $("dropTitle").textContent = "Drop an exterior video to analyze";
      $("dropDesc").textContent = "Optimized frame-skipping pipeline · MP4, MKV, AVI, MOV";
      $("browseBtn").textContent = "Browse Video";
      $("detectBtnLabel").textContent = "Start Detection";
      $("imagePresetWrap").classList.add("hidden");
      $("videoPresetWrap").classList.remove("hidden");
    }
  }

  function showError(msg) {
    $("studioError").textContent = msg;
    $("studioError").classList.remove("hidden");
  }

  function hideError() {
    $("studioError").classList.add("hidden");
  }

  function formatBytes(b) {
    if (b < 1024) return `${b} B`;
    if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
    return `${(b / (1024 * 1024)).toFixed(2)} MB`;
  }

  function resetWorkspace() {
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = null;
    state.file = null;
    state.detections = [];
    state.originalImageEl = null;
    state.hoveredDetId = null;
    hideError();

    $("fileInput").value = "";
    $("selectedBar").classList.add("hidden");
    $("imageCanvasStage").classList.add("hidden");
    $("videoStage").classList.add("hidden");
    $("videoProgressBox").classList.add("hidden");
    $("videoPlayer").classList.add("hidden");
    $("exportRow").classList.add("hidden");
    $("dropzone").classList.remove("hidden");
    $("resultStatusBadge").textContent = "Idle";
    $("resultStatusBadge").classList.remove("live");
    $("resTotal").textContent = "0";
    $("resClasses").textContent = "0";
    $("resAvgConf").textContent = "—";
    $("resTime").textContent = "—";
    $("resultList").innerHTML = `<div class="empty-state"><p>Upload an image or video and run detection to inspect bounding boxes, class labels, and confidence scores.</p></div>`;
    $("listHint").textContent = "";
    $("detectBtn").disabled = false;
  }

  function handleFile(file) {
    if (!file) return;
    hideError();
    const ext = "." + file.name.split(".").pop().toLowerCase();
    if (IMAGE_EXTS.includes(ext) && state.mode !== "image") setMode("image");
    if (VIDEO_EXTS.includes(ext) && state.mode !== "video") setMode("video");

    const allowed = state.mode === "image" ? IMAGE_EXTS : VIDEO_EXTS;
    if (!allowed.includes(ext)) {
      showError(`Unsupported format "${ext}". Allowed: ${allowed.join(", ")}`);
      return;
    }

    state.file = file;
    $("fileTag").textContent = ext.replace(".", "").toUpperCase();
    $("selectedName").textContent = file.name;
    $("selectedMeta").textContent = formatBytes(file.size);
    $("selectedBar").classList.remove("hidden");
    $("dropzone").classList.add("hidden");
    $("exportRow").classList.add("hidden");

    if (state.mode === "image") {
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        state.originalImageEl = img;
        state.detections = [];
        $("imageCanvasStage").classList.remove("hidden");
        $("stageDim").textContent = `${img.naturalWidth} × ${img.naturalHeight} px`;
        draw2DCanvas();
      };
      img.src = url;
    } else {
      $("videoStage").classList.remove("hidden");
      $("videoProgressBox").classList.add("hidden");
      $("videoPlayer").classList.remove("hidden");
      $("videoPlayer").src = URL.createObjectURL(file);
      $("videoPlayer").load();
    }
  }

  /* ---------------- Genuine 2D HTML5 Canvas Rendering ---------------- */
  function draw2DCanvas() {
    const img = state.originalImageEl;
    if (!img) return;
    const canvas = $("detectionCanvas");
    const ctx = canvas.getContext("2d");

    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

    if (state.viewMode === "original" || !state.detections.length) return;

    const scale = Math.max(0.7, Math.min(2.2, Math.min(canvas.width, canvas.height) / 680));
    const lineW = Math.max(2, 2.8 * scale);
    const fontSize = Math.round(14 * scale);
    ctx.font = `600 ${fontSize}px Inter, -apple-system, sans-serif`;

    state.detections.forEach((d) => {
      const [nx1, ny1, nx2, ny2] = d.xyxy_norm;
      const x1 = nx1 * canvas.width;
      const y1 = ny1 * canvas.height;
      const w = (nx2 - nx1) * canvas.width;
      const h = (ny2 - ny1) * canvas.height;
      const isDim = state.hoveredDetId !== null && state.hoveredDetId !== d.id;

      ctx.save();
      ctx.globalAlpha = isDim ? 0.22 : 1.0;

      // Soft translucent box tint
      ctx.fillStyle = d.color + "1c";
      ctx.fillRect(x1, y1, w, h);

      // Clean 2D bounding box
      ctx.strokeStyle = d.color;
      ctx.lineWidth = state.hoveredDetId === d.id ? lineW * 1.65 : lineW;
      ctx.strokeRect(x1, y1, w, h);

      // Crisp label pill
      const text = `${d.label} ${Math.round(d.confidence * 100)}%`;
      const tw = ctx.measureText(text).width;
      const px = 8 * scale;
      const py = 5 * scale;
      const pillW = tw + px * 2;
      const pillH = fontSize + py * 2;
      const labelY = Math.max(0, y1 - pillH);

      ctx.fillStyle = d.color;
      ctx.beginPath();
      ctx.roundRect(x1, labelY, pillW, pillH, [6 * scale, 6 * scale, 0, 0]);
      ctx.fill();

      ctx.fillStyle = "#ffffff";
      ctx.textBaseline = "middle";
      ctx.fillText(text, x1 + px, labelY + pillH / 2 + 0.5);
      ctx.restore();
    });
  }

  /* ---------------- Run Real Backend Detection ---------------- */
  async function runDetection() {
    if (!state.file) return;
    hideError();
    $("detectBtn").disabled = true;
    $("resultStatusBadge").textContent = "Processing";
    $("resultStatusBadge").classList.add("live");

    const form = new FormData();
    form.append("file", state.file);
    form.append("conf", state.conf.toString());
    form.append("iou", "0.45");
    form.append("include_all_coco", state.includeAllCoco ? "true" : "false");
    if (!state.includeAllCoco && state.selectedClassIds.size > 0) {
      form.append("classes", Array.from(state.selectedClassIds).join(","));
    }

    if (state.mode === "image") {
      form.append("imgsz", $("imageSizeSelect").value);
      $("imageScanBeam").classList.remove("hidden");

      try {
        const res = await fetch(apiUrl("/api/detect/image"), { method: "POST", body: form });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Detection failed.");

        state.detections = data.detections || [];
        state.viewMode = "annotated";
        document.querySelectorAll(".view-pill").forEach((p) => {
          p.classList.toggle("active", p.dataset.view === "annotated");
        });
        draw2DCanvas();

        const avgC =
          state.detections.length > 0
            ? (state.detections.reduce((a, b) => a + b.confidence, 0) / state.detections.length) * 100
            : 0;

        $("resTotal").textContent = data.total_detections;
        $("resClasses").textContent = data.summary.length;
        $("resAvgConf").textContent = state.detections.length ? `${avgC.toFixed(1)}%` : "—";
        $("resTime").textContent = `${data.inference_ms} ms`;
        $("resultStatusBadge").textContent = "Completed";

        $("downloadPrimary").href = apiUrl(data.download_url);
        $("downloadPrimary").setAttribute("download", data.download_name);
        $("downloadLabel").textContent = `Download ${data.download_name.split(".").pop().toUpperCase()}`;
        $("downloadSecondary").classList.add("hidden");
        $("exportRow").classList.remove("hidden");

        renderImageObjectList(state.detections);
        refreshAnalytics();
      } catch (err) {
        showError(err.message);
        $("resultStatusBadge").textContent = "Error";
        $("resultStatusBadge").classList.remove("live");
      } finally {
        $("imageScanBeam").classList.add("hidden");
        $("detectBtn").disabled = false;
      }
    } else {
      const [skip, vsz, maxw] = $("videoPresetSelect").value.split(",");
      form.append("frame_skip", skip);
      form.append("imgsz", vsz);
      form.append("max_width", maxw);

      $("videoPlayer").classList.add("hidden");
      $("videoProgressBox").classList.remove("hidden");
      $("livePreviewBox").classList.add("hidden");
      $("vpPct").textContent = "0%";
      $("vpFill").style.width = "2%";
      $("vpTitle").textContent = "Uploading Video…";

      try {
        const res = await fetch(apiUrl("/api/detect/video"), { method: "POST", body: form });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Video upload failed.");
        pollVideo(data.job_id);
      } catch (err) {
        showError(err.message);
        $("detectBtn").disabled = false;
        $("resultStatusBadge").textContent = "Error";
        $("resultStatusBadge").classList.remove("live");
      }
    }
  }

  function pollVideo(jobId) {
    state.pollTimer = setInterval(async () => {
      try {
        const res = await fetch(apiUrl(`/api/jobs/${jobId}`));
        const job = await res.json();
        if (!res.ok) throw new Error(job.detail || "Job tracking failed.");

        if (job.status === "error") {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          $("detectBtn").disabled = false;
          showError(job.error || "Video processing failed.");
          return;
        }

        $("vpTitle").textContent = "Processing Video…";
        $("vpSub").textContent = `Skip ${job.frame_skip} · ${job.imgsz}px · ${job.width || "—"}×${job.height || "—"}`;
        $("vpPct").textContent = `${Math.round(job.progress || 0)}%`;
        $("vpFill").style.width = `${Math.max(2, job.progress || 0)}%`;
        $("vpFrames").textContent = `${job.processed_frames || 0} / ${job.total_frames || "?"}`;
        $("vpFps").textContent = `${job.processing_fps || 0} fps`;
        $("vpElapsed").textContent = `${job.elapsed_s || 0}s`;
        $("vpEta").textContent = job.eta_s > 0 ? `${job.eta_s}s` : "finishing…";

        if (job.preview_img_url && job.live_ts) {
          $("livePreviewBox").classList.remove("hidden");
          $("livePreviewImg").src = `${apiUrl(job.preview_img_url)}?t=${job.live_ts}`;
        }

        if (job.status === "done") {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          $("detectBtn").disabled = false;
          $("videoProgressBox").classList.add("hidden");
          $("videoPlayer").classList.remove("hidden");
          $("videoPlayer").src = `${apiUrl(job.video_preview_url)}?t=${Date.now()}`;
          $("videoPlayer").load();

          $("resTotal").textContent = job.total_detections_sum || 0;
          $("resClasses").textContent = (job.summary || []).length;
          const topConf = (job.summary || []).length
            ? (job.summary.reduce((a, b) => a + b.max_conf, 0) / job.summary.length) * 100
            : 0;
          $("resAvgConf").textContent = (job.summary || []).length ? `${topConf.toFixed(0)}% max` : "—";
          $("resTime").textContent = `${job.elapsed_s}s`;
          $("resultStatusBadge").textContent = `${job.processing_fps} fps`;

          $("downloadPrimary").href = apiUrl(job.download_url);
          $("downloadPrimary").setAttribute("download", job.download_name);
          $("downloadLabel").textContent = `Download MP4 (${job.output_size_mb} MB)`;
          if (job.download_webm_url) {
            $("downloadSecondary").href = apiUrl(job.download_webm_url);
            $("downloadSecondary").setAttribute("download", job.download_webm_name);
            $("downloadSecondary").classList.remove("hidden");
          }
          $("exportRow").classList.remove("hidden");

          renderVideoSummaryList(job.summary || []);
          refreshAnalytics();
        }
      } catch (err) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        $("detectBtn").disabled = false;
        showError(err.message);
      }
    }, 650);
  }

  function renderImageObjectList(detections) {
    const list = $("resultList");
    list.innerHTML = "";
    $("listTitle").textContent = "Detected Objects";
    $("listHint").textContent = detections.length ? "hover to highlight" : "";

    if (!detections.length) {
      list.innerHTML = `<div class="empty-state"><p>No objects found at this confidence threshold.</p></div>`;
      return;
    }

    detections.forEach((d) => {
      const item = document.createElement("div");
      item.className = "obj-item";
      item.style.setProperty("--item-color", d.color);
      item.innerHTML = `<span class="obj-left"><span class="obj-dot"></span><strong>${d.label}</strong></span><span class="obj-conf">${(d.confidence * 100).toFixed(1)}%</span>`;
      item.addEventListener("pointerenter", () => {
        state.hoveredDetId = d.id;
        draw2DCanvas();
      });
      item.addEventListener("pointerleave", () => {
        state.hoveredDetId = null;
        draw2DCanvas();
      });
      list.appendChild(item);
    });
  }

  function renderVideoSummaryList(summary) {
    const list = $("resultList");
    list.innerHTML = "";
    $("listTitle").textContent = "Class Distribution";
    $("listHint").textContent = "across inferred frames";

    if (!summary.length) {
      list.innerHTML = `<div class="empty-state"><p>No objects detected in this video.</p></div>`;
      return;
    }

    summary.forEach((s) => {
      const item = document.createElement("div");
      item.className = "obj-item";
      item.style.setProperty("--item-color", s.color);
      item.innerHTML = `<span class="obj-left"><span class="obj-dot"></span><strong>${s.label}</strong></span><span class="obj-conf">${s.count} · ${(s.max_conf * 100).toFixed(0)}%</span>`;
      list.appendChild(item);
    });
  }

  /* ---------------- Real Backend Analytics Dashboard ---------------- */
  async function refreshAnalytics() {
    try {
      const res = await fetch(apiUrl("/api/analytics"));
      const data = await res.json();

      $("anImages").textContent = data.total_images;
      $("anVideos").textContent = data.total_videos;
      $("anObjects").textContent = data.total_objects;
      $("anConf").textContent = `${data.avg_confidence}%`;
      $("anTime").textContent = `${data.avg_processing_ms} ms`;
      $("anFps").textContent = data.last_fps != null ? `${data.last_fps}` : "—";

      if (typeof Chart === "undefined") return;
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      const tickColor = isDark ? "#94a3b8" : "#667085";
      const gridColor = isDark ? "rgba(148,163,184,0.12)" : "rgba(16,24,40,0.06)";

      // Class distribution chart
      const cLabels = data.class_distribution.map((x) => x.label);
      const cVals = data.class_distribution.map((x) => x.count);
      if (state.charts.classChart) state.charts.classChart.destroy();
      state.charts.classChart = new Chart($("classChart"), {
        type: "bar",
        data: {
          labels: cLabels.length ? cLabels : ["No detections yet"],
          datasets: [{ label: "Count", data: cVals.length ? cVals : [0], backgroundColor: "#2563EB", borderRadius: 8 }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { ticks: { color: tickColor }, grid: { display: false } },
            y: { beginAtZero: true, ticks: { color: tickColor, precision: 0 }, grid: { color: gridColor } },
          },
        },
      });

      // Confidence distribution chart
      const confBuckets = data.confidence_distribution || {};
      const bLabels = ["<50%", "50-65%", "65-80%", "80-90%", "90-100%"];
      const bVals = bLabels.map((k) => confBuckets[k] || 0);
      if (state.charts.confChart) state.charts.confChart.destroy();
      state.charts.confChart = new Chart($("confChart"), {
        type: "doughnut",
        data: {
          labels: bLabels,
          datasets: [
            {
              data: bVals,
              backgroundColor: ["#94a3b8", "#60a5fa", "#3b82f6", "#2563eb", "#16a34a"],
              borderWidth: 0,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: "bottom", labels: { color: tickColor } } },
        },
      });

      // History chart
      const hist = data.history || [];
      if (state.charts.historyChart) state.charts.historyChart.destroy();
      state.charts.historyChart = new Chart($("historyChart"), {
        type: "line",
        data: {
          labels: hist.length ? hist.map((h) => h.timestamp) : ["Start"],
          datasets: [
            {
              label: "Objects Detected",
              data: hist.length ? hist.map((h) => h.objects) : [0],
              borderColor: "#2563EB",
              backgroundColor: "rgba(37,99,235,0.12)",
              fill: true,
              tension: 0.35,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { labels: { color: tickColor } } },
          scales: {
            x: { ticks: { color: tickColor }, grid: { display: false } },
            y: { beginAtZero: true, ticks: { color: tickColor, precision: 0 }, grid: { color: gridColor } },
          },
        },
      });
    } catch {
      // Analytics endpoint optional during offline mode
    }
  }

  /* ---------------- Wire Events ---------------- */
  function bindEvents() {
    document.querySelectorAll(".seg-tab").forEach((tab) => {
      tab.addEventListener("click", () => setMode(tab.dataset.mode));
    });

    $("confSlider").addEventListener("input", () => {
      state.conf = parseFloat($("confSlider").value);
      $("confReadout").textContent = `${Math.round(state.conf * 100)}%`;
    });

    $("allCocoCheckbox").addEventListener("change", () => {
      state.includeAllCoco = $("allCocoCheckbox").checked;
    });

    $("browseBtn").addEventListener("click", (e) => {
      e.stopPropagation();
      $("fileInput").click();
    });
    $("dropzone").addEventListener("click", () => $("fileInput").click());
    $("fileInput").addEventListener("change", () => {
      if ($("fileInput").files?.[0]) handleFile($("fileInput").files[0]);
    });

    ["dragenter", "dragover"].forEach((ev) => {
      $("dropzone").addEventListener(ev, (e) => {
        e.preventDefault();
        $("dropzone").classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      $("dropzone").addEventListener(ev, (e) => {
        e.preventDefault();
        $("dropzone").classList.remove("dragover");
      });
    });
    $("dropzone").addEventListener("drop", (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) handleFile(f);
    });

    $("resetBtn").addEventListener("click", resetWorkspace);
    $("detectBtn").addEventListener("click", runDetection);

    document.querySelectorAll(".view-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.viewMode = pill.dataset.view;
        document.querySelectorAll(".view-pill").forEach((p) => p.classList.toggle("active", p === pill));
        draw2DCanvas();
      });
    });
  }

  window.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initMotion();
    bindEvents();
    loadInfo();
    refreshAnalytics();
    // Wait briefly for deferred Three.js/Chart.js if needed
    setTimeout(() => {
      initHero3D();
      refreshAnalytics();
    }, 120);
  });
})();
