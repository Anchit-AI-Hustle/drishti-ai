/* Drishti AI - 17-Module Enterprise Intelligence Dashboard Client */

const API_BASE = window.DRISHTI_API_BASE || "";

const MODULES = [
  { id: "overview", code: "01", label: "Intelligence Overview" },
  { id: "studio", code: "02", label: "Visual Analysis Studio" },
  { id: "video", code: "03", label: "Video Intelligence" },
  { id: "image", code: "04", label: "Image Intelligence" },
  { id: "audio", code: "05", label: "Audio Intelligence" },
  { id: "vsr", code: "06", label: "Visual Speech Research" },
  { id: "events", code: "07", label: "Event Detection" },
  { id: "tracking", code: "08", label: "Object Tracking" },
  { id: "spatial", code: "09", label: "Spatial Intelligence" },
  { id: "geospatial", code: "10", label: "Geospatial Intelligence" },
  { id: "models", code: "11", label: "Model Management" },
  { id: "datasets", code: "12", label: "Dataset Management" },
  { id: "pipelines", code: "13", label: "Processing Pipelines" },
  { id: "api-mgmt", code: "14", label: "API Management" },
  { id: "evaluation", code: "15", label: "Evaluation Centre" },
  { id: "monitoring", code: "16", label: "System Monitoring" },
  { id: "security", code: "17", label: "Security & Permissions" },
];

const state = {
  tab: "overview",
  token: localStorage.getItem("drishti_token") || "",
  user: JSON.parse(localStorage.getItem("drishti_user") || "null"),
  lastVideoJob: null,
  lastImageRes: null,
  lastAudioRes: null,
  lastVsrRes: null,
  lastEvalRes: null,
  map: null,
};

function esc(val) {
  return String(val ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function apiFetch(path, opts = {}) {
  const headers = Object.assign({}, opts.headers || {});
  if (state.token) headers["Authorization"] = `Bearer ${state.token}`;
  const resp = await fetch(`${API_BASE}${path}`, { ...opts, headers });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
  return data;
}

function renderSidebar() {
  const el = document.getElementById("sidebar");
  el.innerHTML = MODULES.map(
    (m) => `<button class="nav-item ${state.tab === m.id ? "active" : ""}" data-tab="${m.id}" type="button">
      <span class="nav-code">${m.code}</span><span>${esc(m.label)}</span>
    </button>`
  ).join("");
  el.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.tab = btn.dataset.tab;
      el.classList.remove("open");
      renderSidebar();
      renderView();
    });
  });
}

function updateAuthButton() {
  const btn = document.getElementById("auth-btn");
  if (state.user) {
    btn.textContent = `${state.user.role.toUpperCase()}: Sign Out`;
  } else {
    btn.textContent = "Sign In";
  }
}

async function checkHealth() {
  const pill = document.getElementById("health-pill");
  try {
    const h = await fetch(`${API_BASE}/api/v1/health`).then((r) => r.json());
    pill.className = "pill pill-ok";
    pill.textContent = `API Online (${h.inference_runtime})`;
  } catch {
    pill.className = "pill pill-danger";
    pill.textContent = "API Offline";
  }
}

function requireAuthBanner() {
  return `<div class="card">
    <h2>Authentication Required</h2>
    <p>Sign in with your Drishti AI account (or use the Sign In button above) to run live inference, inspect events, and manage API clients.</p>
    <button class="btn btn-primary" type="button" onclick="document.getElementById('auth-modal').classList.remove('hidden')">Open Sign In</button>
  </div>`;
}

async function renderView() {
  const root = document.getElementById("main-view");
  if (state.map) {
    state.map.remove();
    state.map = null;
  }
  if (!state.token) {
    root.innerHTML = requireAuthBanner();
    return;
  }

  root.innerHTML = `<div class="loading-box">Loading ${esc(MODULES.find((m) => m.id === state.tab)?.label || "")}...</div>`;

  try {
    if (state.tab === "overview") return await renderOverview(root);
    if (state.tab === "studio" || state.tab === "video") return renderVideoStudio(root);
    if (state.tab === "image") return renderImageStudio(root);
    if (state.tab === "audio") return renderAudioStudio(root);
    if (state.tab === "vsr") return await renderVsr(root);
    if (state.tab === "events") return await renderEvents(root);
    if (state.tab === "tracking" || state.tab === "spatial") return await renderTrackingSpatial(root);
    if (state.tab === "geospatial") return await renderGeospatial(root);
    if (state.tab === "models") return await renderModels(root);
    if (state.tab === "datasets") return await renderDatasets(root);
    if (state.tab === "pipelines") return await renderPipelines(root);
    if (state.tab === "api-mgmt") return await renderApiMgmt(root);
    if (state.tab === "evaluation") return await renderEvaluation(root);
    if (state.tab === "monitoring") return await renderMonitoring(root);
    if (state.tab === "security") return await renderSecurity(root);
  } catch (err) {
    root.innerHTML = `<div class="card"><div class="error-text">Error loading module: ${esc(err.message)}</div></div>`;
  }
}

async function renderOverview(root) {
  const data = await apiFetch("/api/v1/overview");
  const k = data.kpis;
  root.innerHTML = `
    <div class="section-head">
      <div><h1>Intelligence Overview</h1><p>Live operational telemetry from Drishti AI SQLite WAL &amp; CPU Vision/Audio engines.</p></div>
      <button class="btn btn-primary" type="button" id="quick-sim-btn">Run Quick Collision-Course Analysis</button>
    </div>
    <div class="kpi-grid">
      <div class="card kpi-card"><div class="kpi-label">Processing Jobs</div><div class="kpi-value">${k.processing_jobs}</div></div>
      <div class="card kpi-card"><div class="kpi-label">Observable Events</div><div class="kpi-value">${k.events_detected}</div></div>
      <div class="card kpi-card"><div class="kpi-label">Precursor Risks</div><div class="kpi-value">${k.precursor_risks}</div></div>
      <div class="card kpi-card"><div class="kpi-label">Object Tracks</div><div class="kpi-value">${k.object_tracks}</div></div>
      <div class="card kpi-card"><div class="kpi-label">Active Local Models</div><div class="kpi-value">${k.active_local_models}</div></div>
      <div class="card kpi-card"><div class="kpi-label">Avg Latency</div><div class="kpi-value">${k.avg_latency_ms} ms</div></div>
    </div>
    <div class="card">
      <h3>Recent Observable Events</h3>
      ${data.recent_events.length ? `<div class="table-wrap"><table>
        <thead><tr><th>Event Type</th><th>Category</th><th>Observed Fact</th><th>Confidence</th><th>Severity</th><th>City</th></tr></thead>
        <tbody>${data.recent_events.map((e) => `<tr>
          <td><strong>${esc(e.event_type)}</strong>${e.is_precursor_risk ? ' <span class="pill pill-warn">Precursor</span>' : ""}</td>
          <td>${esc(e.event_category)}</td>
          <td>${esc(e.observed_event)}</td>
          <td>${(e.confidence * 100).toFixed(1)}%</td>
          <td><span class="pill ${e.severity === "critical" ? "pill-danger" : "pill-warn"}">${esc(e.severity)}</span></td>
          <td>${esc(e.city || "-")}</td>
        </tr>`).join("")}</tbody>
      </table></div>` : `<p class="hint">No events processed yet. Run a live analysis in Visual Analysis Studio or click "Run Quick Collision-Course Analysis".</p>`}
    </div>`;
  document.getElementById("quick-sim-btn").addEventListener("click", async () => {
    state.lastVideoJob = await apiFetch("/api/v1/analyze/video/synthetic", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scenario: "collision_course", condition: "daylight_clear", num_frames: 6, city: "Noida" }),
    });
    state.tab = "studio";
    renderSidebar();
    renderView();
  });
}

function renderVideoStudio(root) {
  const job = state.lastVideoJob;
  root.innerHTML = `
    <div class="section-head">
      <div><h1>${state.tab === "video" ? "Video Intelligence" : "Visual Analysis Studio"}</h1>
      <p>Run real multi-frame OpenCV tracking, Farneback optical flow, Time-to-Collision precursor detection, and grounded Visual Q&amp;A.</p></div>
    </div>
    <div class="card">
      <form id="video-sim-form" class="form-row">
        <label>Scenario
          <select id="sim-scenario">
            <option value="collision_course">Vehicle Collision Course / Impact</option>
            <option value="fire_plume">Developing Fire / Flame Plume</option>
            <option value="wrong_way">Wrong-Side Driving (Optical Flow)</option>
            <option value="crowd_surge">Crowd / Motion Surge</option>
            <option value="unattended_object">Unattended Static Object Dwell</option>
            <option value="normal_benign">Normal Benign Traffic</option>
          </select>
        </label>
        <label>Lighting / Weather
          <select id="sim-condition">
            <option value="daylight_clear">Daylight Clear</option>
            <option value="low_light_night">Low-Light Night</option>
            <option value="fog_low_contrast">Fog / Low Contrast</option>
            <option value="crowded_scene">Crowded Scene</option>
          </select>
        </label>
        <label>City
          <input id="sim-city" value="Noida" />
        </label>
        <button class="btn btn-primary" type="submit">Run Real OpenCV Sequence</button>
      </form>
    </div>
    ${job ? `<div class="grid-2">
      <div class="card">
        <h3>Analyzed Frame &amp; Summary (${esc(job.job_id)})</h3>
        <img class="preview-img" src="data:image/jpeg;base64,${job.preview_jpeg_b64}" alt="Analyzed frame preview" />
        <p>${esc(job.analysis.video_summary)}</p>
        <div class="hint">Evidence SHA-256: <code>${esc(job.evidence_sha256)}</code></div>
      </div>
      <div class="card">
        <h3>Detected Events &amp; Sequence Reconstruction</h3>
        ${job.events.length ? job.events.map((e) => `<div class="card" style="padding:10px;">
          <div><strong>${esc(e.event_type)}</strong> <span class="pill pill-danger">${(e.confidence * 100).toFixed(1)}%</span></div>
          <div><small><strong>Observed:</strong> ${esc(e.observed_event)}</small></div>
          <div><small><strong>AI Interpretation:</strong> ${esc(e.ai_interpretation)}</small></div>
          <div><small><strong>Sequence:</strong> ${esc((e.sequence_steps || []).join(" -> "))}</small></div>
        </div>`).join("") : `<p class="hint">No anomalous events crossed thresholds in this sequence.</p>`}
        <h3>Grounded Visual Q&amp;A</h3>
        <form id="vqa-form" class="form-row">
          <input id="vqa-q" style="flex:1" placeholder="Ask e.g. Is there a collision precursor or fire?" required />
          <button class="btn btn-primary" type="submit">Ask</button>
        </form>
        <div id="vqa-out" class="code-box" style="margin-top:10px;">Ask a question grounded in job ${esc(job.job_id)}.</div>
      </div>
    </div>` : ""}`;

  document.getElementById("video-sim-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    state.lastVideoJob = await apiFetch("/api/v1/analyze/video/synthetic", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scenario: document.getElementById("sim-scenario").value,
        condition: document.getElementById("sim-condition").value,
        city: document.getElementById("sim-city").value || "Noida",
        num_frames: 6,
      }),
    });
    renderVideoStudio(root);
  });

  const vqaForm = document.getElementById("vqa-form");
  if (vqaForm && job) {
    vqaForm.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const res = await apiFetch("/api/v1/analyze/vqa", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_id: job.job_id, question: document.getElementById("vqa-q").value }),
      });
      document.getElementById("vqa-out").textContent = JSON.stringify(res, null, 2);
    });
  }
}

function renderImageStudio(root) {
  root.innerHTML = `
    <div class="section-head"><div><h1>Image Intelligence</h1><p>Upload any JPEG/PNG image for real OpenCV HOG + contour detection, flame-band inspection, and image quality scoring.</p></div></div>
    <div class="card">
      <form id="img-upload-form" class="form-row">
        <label>Image File (JPEG/PNG)<input id="img-file" type="file" accept="image/*" required /></label>
        <label>City<input id="img-city" value="Delhi" /></label>
        <button class="btn btn-primary" type="submit">Analyze Image</button>
      </form>
    </div>
    ${state.lastImageRes ? `<div class="card"><h3>Image Analysis Output</h3><pre class="code-box">${esc(JSON.stringify(state.lastImageRes, null, 2))}</pre></div>` : ""}`;
  document.getElementById("img-upload-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const fd = new FormData();
    fd.append("file", document.getElementById("img-file").files[0]);
    fd.append("city", document.getElementById("img-city").value);
    state.lastImageRes = await apiFetch("/api/v1/analyze/image", { method: "POST", body: fd });
    renderImageStudio(root);
  });
}

function renderAudioStudio(root) {
  root.innerHTML = `
    <div class="section-head"><div><h1>Audio Intelligence</h1><p>Real WAV/PCM FFT spectral analysis, VAD energy gating, impact/distress/siren classification, and honest STT status (never fabricates dialogue).</p></div></div>
    <div class="grid-2">
      <div class="card">
        <h3>Run Authorized Synthetic Audio Sample</h3>
        <form id="aud-sim-form" class="form-row">
          <label>Acoustic Signal
            <select id="aud-kind">
              <option value="distress_tone">High-Freq Distress Band (2.4-3.1 kHz)</option>
              <option value="impact_impulse">Crash / Impact Transient Impulse</option>
              <option value="siren_sweep">Emergency Siren Harmonic Sweep</option>
              <option value="ambient_normal">Normal Ambient Noise</option>
            </select>
          </label>
          <button class="btn btn-primary" type="submit">Analyze WAV</button>
        </form>
      </div>
      <div class="card">
        <h3>Upload Authorized 16-bit WAV</h3>
        <form id="aud-up-form" class="form-row">
          <label>WAV File<input id="aud-file" type="file" accept=".wav,audio/wav" required /></label>
          <button class="btn btn-primary" type="submit">Upload &amp; Analyze</button>
        </form>
      </div>
    </div>
    ${state.lastAudioRes ? `<div class="card"><h3>Audio Intelligence Result</h3><pre class="code-box">${esc(JSON.stringify(state.lastAudioRes, null, 2))}</pre></div>` : ""}`;
  document.getElementById("aud-sim-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    state.lastAudioRes = await apiFetch("/api/v1/analyze/audio/synthetic", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind: document.getElementById("aud-kind").value }),
    });
    renderAudioStudio(root);
  });
  document.getElementById("aud-up-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const fd = new FormData();
    fd.append("file", document.getElementById("aud-file").files[0]);
    state.lastAudioRes = await apiFetch("/api/v1/analyze/audio", { method: "POST", body: fd });
    renderAudioStudio(root);
  });
}

async function renderVsr(root) {
  const data = await apiFetch("/api/v1/vsr/research");
  root.innerHTML = `
    <div class="section-head"><div><h1>Visual Speech Research (VSR)</h1><p>${esc(data.policy)}</p></div></div>
    <div class="card">
      <h3>Open-Source VSR Architecture Benchmark Matrix</h3>
      <div class="table-wrap"><table>
        <thead><tr><th>Architecture</th><th>License</th><th>Min Mouth ROI</th><th>Min FPS</th><th>Reported WER</th><th>CCTV Suitability</th></tr></thead>
        <tbody>${data.architectures.map((a) => `<tr>
          <td><strong>${esc(a.architecture)}</strong></td><td>${esc(a.license)}</td><td>${a.min_mouth_roi_px}px</td><td>${a.min_fps}</td><td>${esc(a.reported_wer_lrs3_visual_only)}</td><td>${esc(a.cctv_suitability)}</td>
        </tr>`).join("")}</tbody>
      </table></div>
    </div>
    <div class="card">
      <h3>Test Real VSR Quality &amp; Policy Gate on an Image</h3>
      <form id="vsr-form" class="form-row">
        <label>Frame Image<input id="vsr-file" type="file" accept="image/*" required /></label>
        <label>Consent / Auth Ref<input id="vsr-ref" placeholder="Leave blank to test policy block" /></label>
        <label>FPS<input id="vsr-fps" type="number" value="15" /></label>
        <button class="btn btn-primary" type="submit">Evaluate VSR Suitability</button>
      </form>
      ${state.lastVsrRes ? `<pre class="code-box" style="margin-top:12px;">${esc(JSON.stringify(state.lastVsrRes, null, 2))}</pre>` : ""}
    </div>`;
  document.getElementById("vsr-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const fd = new FormData();
    fd.append("file", document.getElementById("vsr-file").files[0]);
    fd.append("authorized_consent_ref", document.getElementById("vsr-ref").value);
    fd.append("fps", document.getElementById("vsr-fps").value);
    state.lastVsrRes = await apiFetch("/api/v1/vsr/evaluate-frame", { method: "POST", body: fd });
    renderVsr(root);
  });
}

async function renderEvents(root) {
  const data = await apiFetch("/api/v1/events");
  root.innerHTML = `
    <div class="section-head"><div><h1>Event Detection</h1><p>Persisted observable events with sequence reconstruction, uncertainty notes, and SHA-256 evidence hashes.</p></div></div>
    <div class="card"><div class="table-wrap"><table>
      <thead><tr><th>ID</th><th>Category / Type</th><th>Observed Fact vs AI Interpretation</th><th>Confidence</th><th>Precursor</th><th>SHA-256</th></tr></thead>
      <tbody>${data.events.map((e) => `<tr>
        <td><code>${esc(e.id)}</code></td>
        <td><strong>${esc(e.event_type)}</strong><br/><span class="hint">${esc(e.event_category)}</span></td>
        <td><div>${esc(e.observed_event)}</div><div class="hint">${esc(e.ai_interpretation)}</div></td>
        <td>${(e.confidence * 100).toFixed(1)}%</td>
        <td>${e.is_precursor_risk ? '<span class="pill pill-warn">Risk Precursor</span>' : '<span class="pill pill-muted">Incident Cue</span>'}</td>
        <td><code>${esc((e.evidence_sha256 || "").slice(0, 14))}...</code></td>
      </tr>`).join("") || `<tr><td colspan="6" class="hint">No events recorded yet.</td></tr>`}</tbody>
    </table></div></div>`;
}

async function renderTrackingSpatial(root) {
  const data = await apiFetch("/api/v1/tracks");
  root.innerHTML = `
    <div class="section-head"><div><h1>${state.tab === "spatial" ? "Spatial Intelligence" : "Object Tracking"}</h1>
    <p>Persistent multi-object IoU/centroid tracks, velocity vectors (vx, vy), and trajectory histories.</p></div></div>
    <div class="card"><div class="table-wrap"><table>
      <thead><tr><th>Track UID</th><th>Job</th><th>Class</th><th>Frames</th><th>Velocity (vx, vy)</th><th>Speed (px/f)</th><th>Points</th></tr></thead>
      <tbody>${data.tracks.map((t) => `<tr>
        <td><code>${esc(t.track_uid)}</code></td><td><code>${esc(t.job_id)}</code></td><td>${esc(t.label)}</td>
        <td>${t.first_frame} .. ${t.last_frame}</td><td>(${t.velocity_x}, ${t.velocity_y})</td>
        <td>${t.speed_px_per_frame}</td><td>${(t.trajectory || []).length}</td>
      </tr>`).join("") || `<tr><td colspan="7" class="hint">No tracks yet. Run a video sequence in Visual Analysis Studio.</td></tr>`}</tbody>
    </table></div></div>`;
}

async function renderGeospatial(root) {
  const data = await apiFetch("/api/v1/geospatial/intelligence");
  root.innerHTML = `
    <div class="section-head"><div><h1>Geospatial Intelligence</h1><p>Authorized camera network, spatial hotspot clustering, and multi-camera spatio-temporal event correlation.</p></div></div>
    <div class="card"><div id="geo-map" class="map-box"></div></div>
    <div class="grid-2">
      <div class="card"><h3>Hotspot Clusters (${data.hotspots.length})</h3><pre class="code-box">${esc(JSON.stringify(data.hotspots, null, 2))}</pre></div>
      <div class="card"><h3>Multi-Camera Correlations (${data.multicamera_correlations.length})</h3><pre class="code-box">${esc(JSON.stringify(data.multicamera_correlations, null, 2))}</pre></div>
    </div>`;
  const map = L.map("geo-map").setView([22.5937, 78.9629], 5);
  state.map = map;
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { attribution: "&copy; OpenStreetMap" }).addTo(map);
  data.cameras.forEach((c) => {
    L.circleMarker([c.lat, c.lon], { radius: 7, color: "#38bdf8" }).addTo(map).bindPopup(`<b>${esc(c.name)}</b><br/>${esc(c.city)} (${esc(c.legal_auth_ref)})`);
  });
  data.hotspots.forEach((h) => {
    L.circle([h.center_lat, h.center_lon], { radius: h.radius_km * 1000, color: "#ef4444" }).addTo(map).bindPopup(`Hotspot ${esc(h.cluster_id)}: ${h.event_count} events`);
  });
}

async function renderModels(root) {
  const data = await apiFetch("/api/v1/models");
  root.innerHTML = `
    <div class="section-head"><div><h1>Model Management</h1><p>Zero-cost-first local open-source model registry with honest hardware &amp; limitation disclosures.</p></div></div>
    <div class="card"><div class="table-wrap"><table>
      <thead><tr><th>Model</th><th>Modality</th><th>Status</th><th>License</th><th>Hardware</th><th>Limitations</th></tr></thead>
      <tbody>${data.models.map((m) => `<tr>
        <td><strong>${esc(m.name)}</strong><div class="hint">${esc(m.description)}</div></td>
        <td>${esc(m.modality)}</td>
        <td><span class="pill ${m.status === "active" ? "pill-ok" : "pill-warn"}">${esc(m.status)}</span></td>
        <td>${esc(m.license)}</td><td>${esc(m.hardware_requirement)}</td><td class="hint">${esc(m.limitations)}</td>
      </tr>`).join("")}</tbody>
    </table></div></div>`;
}

async function renderDatasets(root) {
  const data = await apiFetch("/api/v1/datasets");
  root.innerHTML = `
    <div class="section-head"><div><h1>Dataset Management</h1><p>Authorized and synthetic evaluation datasets with licensing and environmental condition metadata.</p></div></div>
    <div class="card"><div class="table-wrap"><table>
      <thead><tr><th>Name</th><th>Modality</th><th>License</th><th>Source</th><th>Samples</th><th>Conditions</th></tr></thead>
      <tbody>${data.datasets.map((d) => `<tr>
        <td><strong>${esc(d.name)}</strong></td><td>${esc(d.modality)}</td><td>${esc(d.license)}</td>
        <td>${esc(d.source_type)}</td><td>${d.sample_count}</td><td>${esc((d.conditions || []).join(", "))}</td>
      </tr>`).join("")}</tbody>
    </table></div></div>`;
}

async function renderPipelines(root) {
  const data = await apiFetch("/api/v1/pipelines/jobs");
  root.innerHTML = `
    <div class="section-head"><div><h1>Processing Pipelines</h1><p>Executed vision, temporal, and audio inference jobs with measured latency and throughput.</p></div></div>
    <div class="card"><div class="table-wrap"><table>
      <thead><tr><th>Job ID</th><th>Pipeline</th><th>Model</th><th>Status</th><th>Latency (ms)</th><th>FPS</th><th>Created</th></tr></thead>
      <tbody>${data.jobs.map((j) => `<tr>
        <td><code>${esc(j.id)}</code></td><td>${esc(j.pipeline_type)}</td><td><code>${esc(j.model_id)}</code></td>
        <td><span class="pill pill-ok">${esc(j.status)}</span></td><td>${j.latency_ms ?? "-"}</td><td>${j.fps ?? "-"}</td><td>${esc(j.created_at)}</td>
      </tr>`).join("") || `<tr><td colspan="7" class="hint">No jobs yet.</td></tr>`}</tbody>
    </table></div></div>`;
}

async function renderApiMgmt(root) {
  const [clients, hooks] = await Promise.all([apiFetch("/api/v1/api-clients"), apiFetch("/api/v1/webhooks")]);
  root.innerHTML = `
    <div class="section-head"><div><h1>API Management &amp; Webhooks</h1><p>Service-to-service API clients (e.g. Make India Safe) and HMAC-SHA256 signed webhook endpoints.</p></div></div>
    <div class="grid-2">
      <div class="card">
        <h3>API Clients (${clients.api_clients.length})</h3>
        <div class="table-wrap"><table>
          <thead><tr><th>Name</th><th>Prefix</th><th>Requests</th><th>Scopes</th></tr></thead>
          <tbody>${clients.api_clients.map((c) => `<tr><td>${esc(c.name)}</td><td><code>${esc(c.key_prefix)}...</code></td><td>${c.request_count}</td><td>${esc(c.scopes.join(", "))}</td></tr>`).join("")}</tbody>
        </table></div>
      </div>
      <div class="card">
        <h3>Register Signed Webhook</h3>
        <form id="wh-form" class="form-stack">
          <label>Name<input id="wh-name" placeholder="Make India Safe Receiver" required /></label>
          <label>Target URL<input id="wh-url" placeholder="http://127.0.0.1:8000/api/webhooks/drishti" required /></label>
          <label>HMAC Secret (min 12 chars)<input id="wh-secret" value="drishti_mis_webhook_secret_2026" required /></label>
          <button class="btn btn-primary" type="submit">Register Webhook</button>
        </form>
        <h4 style="margin-top:14px;">Recent Deliveries (${hooks.deliveries.length})</h4>
        <pre class="code-box">${esc(JSON.stringify(hooks.deliveries.slice(0, 8), null, 2))}</pre>
      </div>
    </div>`;
  document.getElementById("wh-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    await apiFetch("/api/v1/webhooks", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: document.getElementById("wh-name").value,
        target_url: document.getElementById("wh-url").value,
        secret: document.getElementById("wh-secret").value,
      }),
    });
    renderApiMgmt(root);
  });
}

async function renderEvaluation(root) {
  const hist = await apiFetch("/api/v1/evaluations");
  root.innerHTML = `
    <div class="section-head">
      <div><h1>Evaluation Centre</h1><p>Measure Precision, Recall, FPR, FNR, Latency, FPS, and ECE Calibration across daylight, night, fog, and crowded conditions.</p></div>
      <button id="run-eval-btn" class="btn btn-primary" type="button">Run Multi-Condition Benchmark</button>
    </div>
    ${state.lastEvalRes ? `<div class="card"><h3>Latest Run Overall: Precision=${state.lastEvalRes.overall.precision}, Recall=${state.lastEvalRes.overall.recall}, FPR=${state.lastEvalRes.overall.fpr}, Avg Latency=${state.lastEvalRes.overall.avg_latency_ms} ms (${state.lastEvalRes.overall.throughput_fps} FPS)</h3><p class="hint">${esc(state.lastEvalRes.hardware_note)}</p></div>` : ""}
    <div class="card"><div class="table-wrap"><table>
      <thead><tr><th>Condition</th><th>Precision</th><th>Recall</th><th>FPR</th><th>FNR</th><th>Latency (ms)</th><th>FPS</th><th>ECE</th></tr></thead>
      <tbody>${hist.evaluations.map((e) => `<tr>
        <td><strong>${esc(e.condition)}</strong></td><td>${e.precision_score}</td><td>${e.recall_score}</td>
        <td>${e.fpr}</td><td>${e.fnr}</td><td>${e.avg_latency_ms}</td><td>${e.throughput_fps}</td><td>${e.ece_calibration}</td>
      </tr>`).join("") || `<tr><td colspan="8" class="hint">Click "Run Multi-Condition Benchmark" to measure live model performance.</td></tr>`}</tbody>
    </table></div></div>`;
  document.getElementById("run-eval-btn").addEventListener("click", async () => {
    state.lastEvalRes = await apiFetch("/api/v1/evaluations/run", { method: "POST" });
    renderEvaluation(root);
  });
}

async function renderMonitoring(root) {
  const data = await apiFetch("/api/v1/system/monitoring");
  root.innerHTML = `
    <div class="section-head"><div><h1>System Monitoring</h1><p>Host hardware profile, measured CPU throughput, and scaling guidance.</p></div></div>
    <div class="card"><pre class="code-box">${esc(JSON.stringify(data, null, 2))}</pre></div>`;
}

async function renderSecurity(root) {
  const data = await apiFetch("/api/v1/security/audit-logs");
  root.innerHTML = `
    <div class="section-head"><div><h1>Security &amp; Permissions</h1><p>Privacy guardrails, tenant isolation, and hash-chained immutable audit log.</p></div>
      <span class="pill ${data.hash_chain_verified ? "pill-ok" : "pill-danger"}">Hash Chain: ${data.hash_chain_verified ? "VERIFIED" : "BROKEN"}</span>
    </div>
    <div class="card"><h3>Privacy Guardrails</h3><pre class="code-box">${esc(JSON.stringify(data.privacy_controls, null, 2))}</pre></div>
    <div class="card"><h3>Immutable Audit Log (${data.audit_logs.length})</h3>
      <div class="table-wrap"><table>
        <thead><tr><th>Time</th><th>Actor</th><th>Action</th><th>Target</th><th>Entry Hash</th></tr></thead>
        <tbody>${data.audit_logs.slice(0, 25).map((a) => `<tr>
          <td>${esc(a.created_at)}</td><td>${esc(a.actor_id)} (${esc(a.actor_role)})</td><td>${esc(a.action)}</td>
          <td>${esc(a.target_type)}:${esc(a.target_id || "-")}</td><td><code>${esc(a.entry_hash.slice(0, 14))}...</code></td>
        </tr>`).join("")}</tbody>
      </table></div>
    </div>`;
}

// Event bindings
document.getElementById("theme-toggle").addEventListener("click", () => {
  const html = document.documentElement;
  const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
  html.setAttribute("data-theme", next);
  document.getElementById("theme-toggle").textContent = next === "dark" ? "Light Theme" : "Dark Theme";
});

document.getElementById("mobile-menu-btn").addEventListener("click", () => {
  document.getElementById("sidebar").classList.toggle("open");
});

document.getElementById("auth-btn").addEventListener("click", () => {
  if (state.user) {
    state.token = "";
    state.user = null;
    localStorage.removeItem("drishti_token");
    localStorage.removeItem("drishti_user");
    updateAuthButton();
    renderView();
  } else {
    document.getElementById("auth-modal").classList.remove("hidden");
  }
});

document.getElementById("auth-close").addEventListener("click", () => {
  document.getElementById("auth-modal").classList.add("hidden");
});

document.getElementById("login-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const errEl = document.getElementById("login-error");
  errEl.classList.add("hidden");
  try {
    const res = await fetch(`${API_BASE}/api/v1/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        email: document.getElementById("login-email").value,
        password: document.getElementById("login-password").value,
      }),
    }).then(async (r) => {
      const d = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);
      return d;
    });
    state.token = res.access_token;
    state.user = res.user;
    localStorage.setItem("drishti_token", state.token);
    localStorage.setItem("drishti_user", JSON.stringify(state.user));
    document.getElementById("auth-modal").classList.add("hidden");
    updateAuthButton();
    renderView();
  } catch (e) {
    errEl.textContent = e.message;
    errEl.classList.remove("hidden");
  }
});

renderSidebar();
updateAuthButton();
checkHealth();
renderView();
