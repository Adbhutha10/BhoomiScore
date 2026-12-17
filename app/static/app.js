let currentApplicationId = null;
let currentDossier = null;
let cachedApplications = [];
let cachedMetadata = null;
let queueFilter = "all";
let queuePage = 1;
const QUEUE_PAGE_SIZE = 8;
let simDebounceTimer = null;

const VIEW_META = {
  overview: { crumb: "Workspace / Portfolio Overview", title: "Portfolio Overview" },
  intake: { crumb: "Workspace / New Farmer Intake", title: "New Farmer Alternative-Data Intake" },
  queue: { crumb: "Workspace / Underwriter Queue", title: "Underwriter Queue" },
  dossier: { crumb: "Active Case / Credit Dossier", title: "Credit Dossier & Agent Trace" },
  copilot: { crumb: "Active Case / AgriCredit Co-Pilot", title: "AgriCredit Co-Pilot & What-If Sandbox" },
  analytics: { crumb: "Governance / Model & Fairness", title: "Model Governance, Fairness & Benchmarks" },
};

const PRESETS = {
  strong: {
    notes: "Farmer: Harpreet Gill, 6 acres wheat in Punjab Doaba, PM-KISAN verified, 9 DBT installments, PMFBY crop insurance active, 12 e-NAM mandi receipts, turnover 6.5 lakh, needs loan 2.2 lakh.",
    farmer_name: "Harpreet Gill",
    social_security_id_masked: "PMK-PB-7721",
    region: "Punjab - Doaba",
    primary_crop: "Wheat",
    irrigation_type: "Canal / Tube-well",
    gov_id_verified: "true",
    land_acres: 6.0,
    crops_per_year: 2,
    annual_farming_turnover_inr: 650000,
    livestock_asset_value_inr: 150000,
    mandi_digital_receipts_count: 12,
    has_crop_insurance: "true",
    dbt_installments_received: 9,
    upi_monthly_txns: 32,
    utility_bill_ontime_ratio: 0.94,
    shg_coop_repayment_score: 0.92,
    existing_informal_debt_inr: 15000,
    requested_loan_inr: 220000,
  },
  moderate: {
    notes: "Farmer: Sunita Pawar, 2.8 acres cotton in Vidarbha, rain-fed farm, no insurance currently, 4 DBT installments, turnover 1.3 lakh, needs loan 90000.",
    farmer_name: "Sunita Pawar",
    social_security_id_masked: "PMK-MH-5190",
    region: "Maharashtra - Vidarbha",
    primary_crop: "Cotton",
    irrigation_type: "Rain-fed",
    gov_id_verified: "true",
    land_acres: 2.8,
    crops_per_year: 1,
    annual_farming_turnover_inr: 130000,
    livestock_asset_value_inr: 40000,
    mandi_digital_receipts_count: 3,
    has_crop_insurance: "false",
    dbt_installments_received: 4,
    upi_monthly_txns: 9,
    utility_bill_ontime_ratio: 0.77,
    shg_coop_repayment_score: 0.75,
    existing_informal_debt_inr: 50000,
    requested_loan_inr: 90000,
  },
  fraud: {
    notes: "Farmer: Vikram Sahu, 1.5 acres paddy in Odisha, unverified social ID, zero mandi receipts, claims turnover 7.5 lakh, needs loan 5 lakh.",
    farmer_name: "Vikram Sahu",
    social_security_id_masked: "UNV-OD-0412",
    region: "Odisha - Coastal",
    primary_crop: "Rice (Paddy)",
    irrigation_type: "Rain-fed",
    gov_id_verified: "false",
    land_acres: 1.5,
    crops_per_year: 1,
    annual_farming_turnover_inr: 750000,
    livestock_asset_value_inr: 10000,
    mandi_digital_receipts_count: 0,
    has_crop_insurance: "false",
    dbt_installments_received: 0,
    upi_monthly_txns: 2,
    utility_bill_ontime_ratio: 0.5,
    shg_coop_repayment_score: 0.42,
    existing_informal_debt_inr: 220000,
    requested_loan_inr: 500000,
  },
};

function showToast(msg) {
  const wrap = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = msg;
  wrap.appendChild(el);
  setTimeout(() => el.remove(), 3400);
}

function escapeHtml(str) {
  return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function renderMarkdownLite(mdText) {
  const lines = escapeHtml(mdText).split("\n");
  let html = "";
  let inList = false;
  let inTable = false;

  const closeList = () => { if (inList) { html += "</ul>"; inList = false; } };
  const closeTable = () => { if (inTable) { html += "</tbody></table>"; inTable = false; } };
  const fmtInline = (s) => s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) { closeList(); closeTable(); continue; }
    if (line.startsWith("|") && line.endsWith("|")) {
      closeList();
      const cells = line.slice(1, -1).split("|").map((c) => c.trim());
      if (cells.every((c) => /^[-:]+$/.test(c))) continue;
      if (!inTable) {
        inTable = true;
        html += `<table class="chat-md-table"><thead><tr>${cells.map((c) => `<th>${fmtInline(c)}</th>`).join("")}</tr></thead><tbody>`;
      } else {
        html += `<tr>${cells.map((c) => `<td>${fmtInline(c)}</td>`).join("")}</tr>`;
      }
      continue;
    }
    closeTable();
    if (/^[•\-*]\s+/.test(line)) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${fmtInline(line.replace(/^[•\-*]\s+/, ""))}</li>`;
    } else {
      closeList();
      html += `<p>${fmtInline(line)}</p>`;
    }
  }
  closeList();
  closeTable();
  return html;
}

function initials(name) {
  return String(name || "?").split(" ").filter(Boolean).slice(0, 2).map((p) => p[0].toUpperCase()).join("");
}

function fmtINR(val) {
  return "INR " + Number(val || 0).toLocaleString("en-IN", { maximumFractionDigits: 0 });
}

function decisionPillClass(decision) {
  if (decision === "Auto-Approve") return "pill-success";
  if (decision === "Approve with Conditions") return "pill-info";
  if (decision === "Manual Review") return "pill-warning";
  return "pill-danger";
}

function fraudPillClass(level) {
  if (level === "Low") return "pill-success";
  if (level === "Medium") return "pill-warning";
  return "pill-danger";
}

window.navigateTo = function (viewName) {
  if (!VIEW_META[viewName]) viewName = "overview";
  document.querySelectorAll(".nav-item, .mnav-item").forEach((b) => {
    b.classList.toggle("active", b.getAttribute("data-view") === viewName);
  });
  document.querySelectorAll(".view").forEach((v) => {
    v.classList.toggle("active", v.id === `view-${viewName}`);
  });
  document.getElementById("topbar-breadcrumb").textContent = VIEW_META[viewName].crumb;
  document.getElementById("topbar-title").textContent = VIEW_META[viewName].title;
  window.location.hash = viewName;
  if (viewName === "analytics") {
    refreshAnalyticsAndFairness();
  }
};

document.querySelectorAll(".nav-item, .mnav-item").forEach((btn) => {
  btn.addEventListener("click", () => navigateTo(btn.getAttribute("data-view")));
});

document.querySelectorAll("[data-dossier-tab]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.getAttribute("data-dossier-tab");
    document.querySelectorAll("[data-dossier-tab]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    document.querySelectorAll(".dossier-pane").forEach((p) => {
      p.classList.toggle("active", p.id === `dossier-tab-${target}`);
    });
  });
});

function populateSelect(id, options) {
  const el = document.getElementById(id);
  el.innerHTML = options.map((o) => `<option value="${o}">${o}</option>`).join("");
}

function fillIntakeFormFromObject(obj) {
  Object.entries(obj).forEach(([k, v]) => {
    if (k === "extraction_notes" || k === "extractor_engine" || k === "raw_text_preview" || k === "filename") return;
    const el = document.getElementById(k);
    if (el) el.value = String(v);
  });
  updateBenchmarkPreview();
}

window.loadPreset = function (key) {
  const p = PRESETS[key];
  if (!p) return;
  document.getElementById("raw-notes").value = p.notes;
  fillIntakeFormFromObject(p);
  showToast(`Loaded "${key}" sample scenario`);
};

function updateBenchmarkPreview() {
  if (!cachedMetadata) return;
  const reg = document.getElementById("region").value;
  const crop = document.getElementById("primary_crop").value;
  const land = Number(document.getElementById("land_acres").value || 1);
  const declared = Number(document.getElementById("annual_farming_turnover_inr").value || 0);
  const meta = cachedMetadata.regional_benchmarks[reg];
  if (!meta) return;

  const est = meta.avg_yield_per_acre_inr * land;
  const ceiling = est * 2.1;
  const overCeiling = declared > ceiling;

  document.getElementById("intake-benchmark-preview").innerHTML = `
    <div class="bench-stat"><span>Selected Region</span><strong>${reg}</strong></div>
    <div class="bench-stat"><span>Climate Risk Index</span><strong>${meta.climate_risk_index} (Rainfall ${meta.rainfall_deviation_pct > 0 ? "+" : ""}${meta.rainfall_deviation_pct}%)</strong></div>
    <div class="bench-stat"><span>Mandi Infrastructure Access</span><strong>${Math.round(meta.mandi_access_score * 100)}%</strong></div>
    <div class="bench-stat"><span>Base Regional Yield (${land} ac · ${crop})</span><strong>${fmtINR(est)}</strong></div>
    <div class="bench-stat ${overCeiling ? "bench-warn" : "bench-ok"}">
      <span>Turnover Sanity Ceiling (2.1×)</span>
      <strong>${fmtINR(ceiling)}</strong>
      <small style="display:block;margin-top:3px;">${overCeiling ? "⚠ Declared turnover exceeds benchmark ceiling" : "✓ Declared turnover within expected range"}</small>
    </div>
  `;
}

async function initMetadata() {
  const res = await fetch("/api/metadata");
  cachedMetadata = await res.json();
  populateSelect("region", cachedMetadata.regions);
  populateSelect("primary_crop", cachedMetadata.crops);
  populateSelect("irrigation_type", cachedMetadata.irrigations);
  populateSelect("sim-irrigation", cachedMetadata.irrigations);

  document.getElementById("region").value = "Madhya Pradesh - Malwa";
  document.getElementById("primary_crop").value = "Soybean";
  document.getElementById("irrigation_type").value = "Mixed";

  ["region", "primary_crop", "land_acres", "annual_farming_turnover_inr"].forEach((id) => {
    document.getElementById(id).addEventListener("input", updateBenchmarkPreview);
    document.getElementById(id).addEventListener("change", updateBenchmarkPreview);
  });
  updateBenchmarkPreview();

  const m = cachedMetadata.model_metrics || {};
  if (m.lightgbm_roc_auc) {
    document.getElementById("model-auc-badge").textContent = `LightGBM ROC-AUC: ${m.lightgbm_roc_auc}`;
  }
  const llm = cachedMetadata.llm_status || {};
  const llmBadge = document.getElementById("llm-status-badge");
  if (llmBadge) {
    if (llm.connected) {
      llmBadge.className = "pill pill-success";
      llmBadge.innerHTML = `<span class="status-dot"></span>Agent LLM: ${llm.provider.toUpperCase()} (${llm.model})`;
    } else {
      llmBadge.className = "pill pill-warning";
      llmBadge.innerHTML = `<span class="status-dot"></span>Agent LLM: Local Fallback`;
    }
  }

  document.getElementById("model-metrics-grid").innerHTML = [
    ["Training Samples", m.n_samples ?? "--"],
    ["Default Base Rate", m.default_rate ? `${(m.default_rate * 100).toFixed(2)}%` : "--"],
    ["LightGBM ROC-AUC", m.lightgbm_roc_auc ?? "--"],
    ["Baseline Logistic ROC-AUC", m.baseline_logistic_roc_auc ?? "--"],
    ["LightGBM PR-AUC", m.lightgbm_pr_auc ?? "--"],
    ["Brier Calibration Score", m.lightgbm_brier_score ?? "--"],
  ]
    .map(([k, v]) => `<div class="metric-kv"><span>${k}</span><strong class="tabular-nums">${v}</strong></div>`)
    .join("");
}

async function refreshAnalyticsAndFairness() {
  if (!cachedMetadata) return;
  const res = await fetch("/api/analytics/fairness");
  const fair = await res.json();

  document.getElementById("fairness-segments-list").innerHTML = Object.entries(
    fair.farm_size_segments || {}
  )
    .map(
      ([seg, stats]) => `
      <div class="fairness-item">
        <div class="fairness-top">
          <strong>${seg}</strong>
          <span class="tabular-nums">${stats.count} apps · Avg Score <strong>${stats.avg_score}</strong></span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${stats.approval_rate_pct}%"></div>
        </div>
        <span class="hint-text tabular-nums">Approval Rate: ${stats.approval_rate_pct}% · High Fraud Flags: ${stats.high_fraud_count}</span>
      </div>`
    )
    .join("");

  const regStats = fair.regional_segments || {};
  document.getElementById("benchmarks-tbody").innerHTML = Object.entries(
    cachedMetadata.regional_benchmarks
  )
    .map(([reg, b]) => {
      const rs = regStats[reg] || { count: 0, avg_score: "--" };
      return `
        <tr>
          <td><strong>${reg}</strong></td>
          <td class="tabular-nums">${b.rainfall_deviation_pct > 0 ? "+" : ""}${b.rainfall_deviation_pct}%</td>
          <td class="tabular-nums">${b.climate_risk_index}</td>
          <td class="tabular-nums">${Math.round(b.mandi_access_score * 100)}%</td>
          <td class="tabular-nums">${fmtINR(b.avg_yield_per_acre_inr)}</td>
          <td class="tabular-nums">${rs.count}</td>
          <td class="tabular-nums"><strong>${rs.avg_score}</strong></td>
        </tr>`;
    })
    .join("");
}

function renderDonut(counts, total) {
  const palette = {
    "Auto-Approve": "#16a34a",
    "Approve with Conditions": "#2563eb",
    "Manual Review": "#d97706",
    "Decline / Micro-Start": "#dc2626",
  };
  const circ = 2 * Math.PI * 52;
  let offset = 0;
  const segments = Object.entries(counts).map(([dec, cnt]) => {
    const frac = cnt / Math.max(total, 1);
    const dash = frac * circ;
    const seg = `<circle cx="74" cy="74" r="52" fill="none" stroke="${palette[dec] || "#0f766e"}" stroke-width="18" stroke-dasharray="${dash} ${circ}" stroke-dashoffset="-${offset}" transform="rotate(-90 74 74)"/>`;
    offset += dash;
    return seg;
  });

  document.getElementById("overview-donut-wrap").innerHTML = `
    <svg viewBox="0 0 148 148" width="148" height="148">
      <circle cx="74" cy="74" r="52" fill="none" stroke="#f1f5f9" stroke-width="18"/>
      ${segments.join("")}
    </svg>
    <div class="donut-center">
      <strong class="tabular-nums">${total}</strong>
      <span>Dossiers</span>
    </div>`;
}

function renderOverview(summary, apps) {
  document.getElementById("kpi-total").textContent = summary.total_applications;
  document.getElementById("kpi-avg-score").textContent = summary.average_credit_score;
  document.getElementById("kpi-approved").textContent = summary.auto_approved_count;
  document.getElementById("kpi-flagged").textContent = summary.high_fraud_flagged_count;
  document.getElementById("nav-queue-count").textContent = summary.total_applications;

  const counts = {};
  apps.forEach((a) => { counts[a.decision] = (counts[a.decision] || 0) + 1; });
  const total = Math.max(apps.length, 1);
  const barColors = {
    "Auto-Approve": "#16a34a",
    "Approve with Conditions": "#2563eb",
    "Manual Review": "#d97706",
    "Decline / Micro-Start": "#dc2626",
  };
  renderDonut(counts, apps.length);

  document.getElementById("overview-decision-bars").innerHTML = Object.entries(counts)
    .map(([dec, cnt]) => {
      const pct = Math.round((cnt / total) * 100);
      return `
        <div>
          <div class="bar-row-head"><span><strong>${dec}</strong></span><span class="tabular-nums">${cnt} (${pct}%)</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${barColors[dec] || "#0f766e"}"></div></div>
        </div>`;
    })
    .join("");

  document.getElementById("overview-recent-tbody").innerHTML = apps
    .slice(0, 6)
    .map(
      (a) => `
      <tr onclick="openApplication('${a.application_id}')">
        <td>
          <div class="farmer-cell">
            <div class="avatar-circle">${initials(a.farmer_name)}</div>
            <div><strong>${a.farmer_name}</strong><span class="sub-id">${a.application_id}</span></div>
          </div>
        </td>
        <td>${a.region} · ${a.primary_crop}</td>
        <td><strong class="tabular-nums">${a.credit_score}</strong></td>
        <td><span class="pill ${decisionPillClass(a.decision)}">${a.decision}</span></td>
        <td><span class="pill ${fraudPillClass(a.fraud_risk_level)}">${a.fraud_risk_level}</span></td>
        <td class="tabular-nums">${fmtINR(a.recommended_credit_limit_inr)}</td>
      </tr>`
    )
    .join("");
}

function getFilteredQueue() {
  const search = document.getElementById("queue-search").value.trim().toLowerCase();
  return cachedApplications.filter((a) => {
    if (queueFilter === "fraud-high" && a.fraud_risk_level !== "High") return false;
    if (queueFilter === "pending-officer" && a.officer_action) return false;
    if (queueFilter !== "all" && queueFilter !== "fraud-high" && queueFilter !== "pending-officer" && a.decision !== queueFilter) return false;
    if (!search) return true;
    return `${a.application_id} ${a.farmer_name} ${a.region} ${a.primary_crop}`.toLowerCase().includes(search);
  });
}

function renderQueueTable() {
  const filtered = getFilteredQueue();
  const totalPages = Math.max(1, Math.ceil(filtered.length / QUEUE_PAGE_SIZE));
  if (queuePage > totalPages) queuePage = totalPages;
  const start = (queuePage - 1) * QUEUE_PAGE_SIZE;
  const pageItems = filtered.slice(start, start + QUEUE_PAGE_SIZE);

  document.getElementById("queue-page-info").textContent =
    `Showing ${pageItems.length} of ${filtered.length} applications (Page ${queuePage} of ${totalPages})`;
  document.getElementById("btn-prev-page").disabled = queuePage <= 1;
  document.getElementById("btn-next-page").disabled = queuePage >= totalPages;

  document.getElementById("queue-table-body").innerHTML = pageItems
    .map(
      (a) => `
      <tr onclick="openApplication('${a.application_id}')">
        <td>
          <div class="farmer-cell">
            <div class="avatar-circle">${initials(a.farmer_name)}</div>
            <div><strong>${a.farmer_name}</strong><span class="sub-id">${a.application_id}</span></div>
          </div>
        </td>
        <td>${a.region}<span class="sub-id">${a.primary_crop}</span></td>
        <td class="tabular-nums">${fmtINR(a.requested_loan_inr)}</td>
        <td><strong class="tabular-nums">${a.credit_score}</strong></td>
        <td><span class="pill ${decisionPillClass(a.decision)}">${a.decision}</span></td>
        <td><span class="pill ${fraudPillClass(a.fraud_risk_level)}">${a.fraud_risk_level}</span></td>
        <td>${a.officer_action ? `<strong>${a.officer_action.final_decision}</strong>` : "Pending"}</td>
        <td>
          <div class="row-actions" onclick="event.stopPropagation()">
            <button type="button" class="btn btn-secondary btn-sm" onclick="openApplication('${a.application_id}')">Inspect</button>
            <button type="button" class="btn btn-danger-ghost btn-sm" onclick="deleteApp('${a.application_id}', '${escapeHtml(a.farmer_name)}')">Delete</button>
          </div>
        </td>
      </tr>`
    )
    .join("");
}

window.deleteApp = async function (appId, farmerName) {
  const res = await fetch(`/api/applications/${appId}`, { method: "DELETE" });
  if (!res.ok) return;
  if (currentApplicationId === appId) {
    currentApplicationId = null;
    currentDossier = null;
    document.getElementById("dossier-content").classList.add("hidden");
    document.getElementById("dossier-empty").classList.remove("hidden");
  }
  await refreshQueue(true);
  showToast(`Removed dossier ${appId} (${farmerName})`);
};

document.getElementById("btn-prev-page").addEventListener("click", () => {
  if (queuePage > 1) { queuePage--; renderQueueTable(); }
});
document.getElementById("btn-next-page").addEventListener("click", () => {
  queuePage++; renderQueueTable();
});

document.getElementById("btn-export-csv").addEventListener("click", () => {
  const rows = getFilteredQueue();
  const headers = ["application_id", "farmer_name", "region", "primary_crop", "credit_score", "decision", "fraud_risk_level", "requested_loan_inr", "recommended_credit_limit_inr", "officer_decision"];
  const csvLines = [headers.join(",")];
  rows.forEach((r) => {
    const vals = [
      r.application_id, r.farmer_name, r.region, r.primary_crop, r.credit_score,
      r.decision, r.fraud_risk_level, r.requested_loan_inr, r.recommended_credit_limit_inr,
      r.officer_action ? r.officer_action.final_decision : "Pending",
    ].map((v) => `"${String(v ?? "").replace(/"/g, '""')}"`);
    csvLines.push(vals.join(","));
  });
  const blob = new Blob([csvLines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "bhoomiscore_queue.csv";
  a.click();
  URL.revokeObjectURL(url);
  showToast(`Exported ${rows.length} applications to CSV`);
});

document.querySelectorAll("#queue-filters .chip-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#queue-filters .chip-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    queueFilter = btn.getAttribute("data-filter");
    queuePage = 1;
    renderQueueTable();
  });
});

document.getElementById("queue-search").addEventListener("input", () => {
  queuePage = 1;
  renderQueueTable();
});

async function refreshQueue(selectFirst = false) {
  const res = await fetch("/api/applications");
  const data = await res.json();
  cachedApplications = data.applications;
  renderOverview(data.summary, cachedApplications);
  renderQueueTable();

  const copilotSelect = document.getElementById("copilot-app-select");
  copilotSelect.innerHTML = cachedApplications
    .map((a) => `<option value="${a.application_id}">${a.farmer_name} (${a.application_id} · ${a.credit_score})</option>`)
    .join("");
  if (currentApplicationId) copilotSelect.value = currentApplicationId;

  if (selectFirst && cachedApplications.length > 0 && !currentApplicationId) {
    await loadDossier(cachedApplications[0].application_id);
  }
}

window.openApplication = async function (appId) {
  await loadDossier(appId);
  navigateTo("dossier");
};

async function loadDossier(appId) {
  const res = await fetch(`/api/applications/${appId}`);
  if (!res.ok) return;
  const d = await res.json();
  renderDossier(d);
}

function syncSandboxFromDossier(d) {
  const ni = d.normalized_input;
  document.getElementById("sim-insurance").checked = Boolean(ni.has_crop_insurance);
  document.getElementById("sim-gov-id").checked = Boolean(ni.gov_id_verified);
  document.getElementById("sim-irrigation").value = ni.irrigation_type;
  document.getElementById("sim-upi").value = Math.min(100, ni.upi_monthly_txns);
  document.getElementById("sim-upi-val").textContent = String(ni.upi_monthly_txns);
  document.getElementById("sim-mandi").value = Math.min(30, ni.mandi_digital_receipts_count);
  document.getElementById("sim-mandi-val").textContent = String(ni.mandi_digital_receipts_count);
  document.getElementById("sim-debt").value = Math.min(300000, ni.existing_informal_debt_inr);
  document.getElementById("sim-debt-val").textContent = fmtINR(ni.existing_informal_debt_inr);
  document.getElementById("sim-loan").value = Math.min(600000, ni.requested_loan_inr);
  document.getElementById("sim-loan-val").textContent = fmtINR(ni.requested_loan_inr);

  document.getElementById("sim-score-display").textContent = `${d.credit_score} → ${d.credit_score}`;
  document.getElementById("sim-limit-display").textContent = fmtINR(d.recommended_credit_limit_inr);
}

async function runLiveSandboxSimulation() {
  if (!currentApplicationId) return;
  const payload = {
    application_id: currentApplicationId,
    has_crop_insurance: document.getElementById("sim-insurance").checked,
    gov_id_verified: document.getElementById("sim-gov-id").checked,
    irrigation_type: document.getElementById("sim-irrigation").value,
    upi_monthly_txns: Number(document.getElementById("sim-upi").value),
    mandi_digital_receipts_count: Number(document.getElementById("sim-mandi").value),
    existing_informal_debt_inr: Number(document.getElementById("sim-debt").value),
    requested_loan_inr: Number(document.getElementById("sim-loan").value),
  };
  const res = await fetch("/api/copilot/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) return;
  const s = await res.json();
  const sign = s.score_delta >= 0 ? "+" : "";
  document.getElementById("sim-score-display").textContent =
    `${s.original_score} → ${s.simulated_score} (${sign}${s.score_delta})`;
  document.getElementById("sim-limit-display").textContent = fmtINR(s.simulated_limit_inr);
}

["sim-insurance", "sim-gov-id", "sim-irrigation", "sim-upi", "sim-mandi", "sim-debt", "sim-loan"].forEach((id) => {
  document.getElementById(id).addEventListener("input", () => {
    document.getElementById("sim-upi-val").textContent = document.getElementById("sim-upi").value;
    document.getElementById("sim-mandi-val").textContent = document.getElementById("sim-mandi").value;
    document.getElementById("sim-debt-val").textContent = fmtINR(document.getElementById("sim-debt").value);
    document.getElementById("sim-loan-val").textContent = fmtINR(document.getElementById("sim-loan").value);
    clearTimeout(simDebounceTimer);
    simDebounceTimer = setTimeout(runLiveSandboxSimulation, 140);
  });
});

document.getElementById("btn-reset-sandbox").addEventListener("click", () => {
  if (currentDossier) {
    syncSandboxFromDossier(currentDossier);
    showToast("Sandbox sliders reset to original dossier");
  }
});

document.getElementById("btn-edit-reevaluate").addEventListener("click", () => {
  if (!currentDossier) return;
  const ni = currentDossier.normalized_input;
  document.getElementById("raw-notes").value = ni.unstructured_notes || "";
  fillIntakeFormFromObject({
    ...ni,
    gov_id_verified: String(ni.gov_id_verified),
    has_crop_insurance: String(ni.has_crop_insurance),
  });
  navigateTo("intake");
  showToast(`Loaded ${ni.farmer_name} into Intake for editing & re-evaluation`);
});

function renderDossier(d) {
  currentApplicationId = d.application_id;
  currentDossier = d;
  document.getElementById("dossier-empty").classList.add("hidden");
  document.getElementById("dossier-content").classList.remove("hidden");

  document.getElementById("sidebar-farmer-name").textContent = d.farmer_name;
  document.getElementById("sidebar-farmer-score").textContent = `${d.application_id} · Score ${d.credit_score}/900`;
  const copilotSelect = document.getElementById("copilot-app-select");
  if (copilotSelect) copilotSelect.value = d.application_id;

  const pct = Math.max(0, Math.min(1, (d.credit_score - 300) / 600));
  const arc = document.getElementById("gauge-arc");
  arc.style.strokeDashoffset = String(220 - 220 * pct);
  arc.style.stroke = d.credit_score >= 730 ? "#16a34a" : d.credit_score >= 630 ? "#0284c7" : "#dc2626";

  document.getElementById("res-score").textContent = d.credit_score;
  document.getElementById("res-id").textContent = d.application_id;
  document.getElementById("res-name").textContent = d.farmer_name;
  document.getElementById("res-location").textContent = `${d.region} · ${d.primary_crop} · ${d.normalized_input.land_acres} acres (${d.normalized_input.irrigation_type})`;

  const decPill = document.getElementById("res-decision-pill");
  decPill.className = `pill ${decisionPillClass(d.decision)}`;
  decPill.textContent = d.decision;

  const frPill = document.getElementById("res-fraud-pill");
  frPill.className = `pill ${fraudPillClass(d.fraud_check.fraud_risk_level)}`;
  frPill.textContent = `Fraud Risk: ${d.fraud_check.fraud_risk_level}`;

  document.getElementById("res-pd").textContent = `${(d.probability_of_default * 100).toFixed(1)}%`;
  document.getElementById("res-tier").textContent = d.risk_tier;
  document.getElementById("res-req").textContent = fmtINR(d.requested_loan_inr);
  document.getElementById("res-limit").textContent = fmtINR(d.recommended_credit_limit_inr);

  const maxAbs = Math.max(...d.top_drivers.map((x) => Math.abs(x.shap_impact)), 0.1);
  document.getElementById("shap-list").innerHTML = d.top_drivers
    .map((drv) => {
      const width = Math.min(100, Math.round((Math.abs(drv.shap_impact) / maxAbs) * 100));
      const sign = drv.shap_impact >= 0 ? "+" : "";
      return `
        <div class="shap-item">
          <div class="shap-header">
            <span><strong>${drv.label}</strong> (${drv.value})</span>
            <span class="tabular-nums ${drv.direction === "positive" ? "text-success" : "text-danger"}">${sign}${drv.shap_impact.toFixed(2)}</span>
          </div>
          <div class="shap-bar-track">
            <div class="shap-bar-fill ${drv.direction === "positive" ? "shap-pos" : "shap-neg"}" style="width:${width}%"></div>
          </div>
        </div>`;
    })
    .join("");

  const fc = d.fraud_check;
  const fraudCls = fc.fraud_risk_level === "Low" ? "fraud-low" : fc.fraud_risk_level === "Medium" ? "fraud-medium" : "fraud-high";
  const flagsHtml = fc.flags.length
    ? `<ul>${fc.flags.map((f) => `<li>${f}</li>`).join("")}</ul>`
    : `<p style="margin:6px 0 0;">All benchmark &amp; IsolationForest anomaly checks passed.</p>`;
  document.getElementById("fraud-box").innerHTML = `
    <div class="fraud-alert-box ${fraudCls}">
      <strong>Level: ${fc.fraud_risk_level}</strong> · IsolationForest Anomaly Index: <strong>${fc.anomaly_score}</strong><br/>
      Regional Turnover Ceiling: <strong>${fmtINR(fc.expected_turnover_upper_inr)}</strong>
      ${flagsHtml}
    </div>`;

  document.getElementById("officer-amount").value = Math.round(
    Math.min(d.requested_loan_inr, d.recommended_credit_limit_inr)
  );
  document.getElementById("officer-status").textContent = d.officer_action
    ? `Recorded: ${d.officer_action.final_decision} (${fmtINR(d.officer_action.approved_amount_inr)}) by ${d.officer_action.officer_name}`
    : "";

  document.getElementById("res-memo").innerHTML = renderMarkdownLite(d.underwriting_memo);
  document.getElementById("res-advisory").innerHTML = renderMarkdownLite(d.farmer_advisory);
  document.getElementById("res-actions").innerHTML = d.improvement_actions.map((a) => `<li>${a}</li>`).join("");
  document.getElementById("res-products").innerHTML = d.recommendations
    .map(
      (p) => `
      <div class="product-card">
        <h4>${p.product_name}</h4>
        <div class="product-stats tabular-nums">${fmtINR(p.recommended_amount_inr)} · ${p.estimated_interest_rate_pct}% p.a. · ${p.tenure_months}m</div>
        <p class="hint-text"><strong>Repayment:</strong> ${p.repayment_structure}</p>
        <p class="hint-text" style="margin-bottom:0;">${p.rationale}</p>
      </div>`
    )
    .join("");

  document.getElementById("trace-timeline").innerHTML = d.agent_trace
    .map((step) => {
      const pills = Object.entries(step.details || {})
        .map(([k, v]) => {
          const val = Array.isArray(v) ? (v.length ? v.join(", ") : "None") : v;
          return `<span class="trace-kv-pill"><strong>${k}:</strong> ${val}</span>`;
        })
        .join("");
      return `
        <div class="trace-step ${step.status}">
          <div class="trace-top">
            <span>Step ${step.step_number} · ${step.agent_or_tool}</span>
            <span class="tabular-nums">${step.status.toUpperCase()} · ${step.duration_ms} ms</span>
          </div>
          <p class="trace-summary">${step.summary}</p>
          <div class="trace-kv-row">${pills}</div>
        </div>`;
    })
    .join("");

  syncSandboxFromDossier(d);

  document.getElementById("copilot-messages").innerHTML = `
    <div class="msg msg-agent">
      <p>Ready to assist on <strong>${d.farmer_name}</strong> (${d.application_id}, Score <strong>${d.credit_score}/900</strong>). Drag the What-If sliders on the left or ask me a question below!</p>
    </div>`;
}

document.getElementById("copilot-app-select").addEventListener("change", async (e) => {
  await loadDossier(e.target.value);
});

async function handleDocumentUpload(file) {
  if (!file) return;
  const formData = new FormData();
  formData.append("file", file);
  document.getElementById("parse-status").textContent = `Parsing ${file.name}...`;
  const res = await fetch("/api/intake/parse-document", { method: "POST", body: formData });
  if (!res.ok) {
    const err = await res.json();
    document.getElementById("parse-status").textContent = err.detail || "Upload failed";
    showToast(err.detail || "Could not parse uploaded file");
    return;
  }
  const parsed = await res.json();
  if (parsed.raw_text_preview) {
    document.getElementById("raw-notes").value = parsed.raw_text_preview;
  }
  fillIntakeFormFromObject(parsed);
  const count = (parsed.extraction_notes || []).length;
  document.getElementById("parse-status").textContent = `Parsed ${file.name}: extracted ${count} fields.`;
  showToast(`Parsed ${file.name} (${count} fields extracted)`);
}

document.getElementById("doc-upload-input").addEventListener("change", (e) => {
  handleDocumentUpload(e.target.files[0]);
});

const dropzone = document.getElementById("upload-dropzone");
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) handleDocumentUpload(e.dataTransfer.files[0]);
});

document.getElementById("btn-parse-notes").addEventListener("click", async () => {
  const raw = document.getElementById("raw-notes").value.trim();
  if (raw.length < 5) return;
  const btn = document.getElementById("btn-parse-notes");
  btn.disabled = true;
  btn.textContent = "Extracting...";
  try {
    const res = await fetch("/api/intake/parse-notes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ raw_text: raw }),
    });
    const parsed = await res.json();
    fillIntakeFormFromObject(parsed);
    const count = (parsed.extraction_notes || []).length;
    document.getElementById("parse-status").textContent = `Extracted ${count} fields into form.`;
    showToast(`Extracted ${count} structured signals from notes`);
  } finally {
    btn.disabled = false;
    btn.textContent = "✦ Extract Signals with AI";
  }
});

document.getElementById("evaluate-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("btn-evaluate");
  btn.disabled = true;
  btn.textContent = "Running 6-Step Agent Pipeline...";

  const payload = {
    farmer_name: document.getElementById("farmer_name").value,
    social_security_id_masked: document.getElementById("social_security_id_masked").value,
    region: document.getElementById("region").value,
    primary_crop: document.getElementById("primary_crop").value,
    irrigation_type: document.getElementById("irrigation_type").value,
    gov_id_verified: document.getElementById("gov_id_verified").value === "true",
    land_acres: Number(document.getElementById("land_acres").value),
    crops_per_year: Number(document.getElementById("crops_per_year").value),
    annual_farming_turnover_inr: Number(document.getElementById("annual_farming_turnover_inr").value),
    livestock_asset_value_inr: Number(document.getElementById("livestock_asset_value_inr").value),
    mandi_digital_receipts_count: Number(document.getElementById("mandi_digital_receipts_count").value),
    has_crop_insurance: document.getElementById("has_crop_insurance").value === "true",
    dbt_installments_received: Number(document.getElementById("dbt_installments_received").value),
    upi_monthly_txns: Number(document.getElementById("upi_monthly_txns").value),
    utility_bill_ontime_ratio: Number(document.getElementById("utility_bill_ontime_ratio").value),
    shg_coop_repayment_score: Number(document.getElementById("shg_coop_repayment_score").value),
    existing_informal_debt_inr: Number(document.getElementById("existing_informal_debt_inr").value),
    requested_loan_inr: Number(document.getElementById("requested_loan_inr").value),
    unstructured_notes: document.getElementById("raw-notes").value,
  };

  try {
    const res = await fetch("/api/applications/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await res.json();
    await refreshQueue(false);
    renderDossier(result);
    navigateTo("dossier");
    showToast(`Evaluated ${result.farmer_name} — Score ${result.credit_score} (${result.decision})`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run 6-Step Agentic Underwriting →";
  }
});

document.getElementById("officer-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!currentApplicationId) return;
  const res = await fetch(`/api/applications/${currentApplicationId}/decision`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      final_decision: document.getElementById("officer-decision").value,
      approved_amount_inr: Number(document.getElementById("officer-amount").value),
      notes: document.getElementById("officer-notes").value,
    }),
  });
  if (res.ok) {
    const saved = await res.json();
    document.getElementById("officer-status").textContent =
      `Saved: ${saved.final_decision} (${fmtINR(saved.approved_amount_inr)})`;
    refreshQueue(false);
    showToast(`Officer decision recorded: ${saved.final_decision}`);
  }
});

async function askCopilot(text) {
  if (!currentApplicationId || !text.trim()) return;
  const box = document.getElementById("copilot-messages");
  const sendBtn = document.getElementById("copilot-send-btn");
  box.innerHTML += `<div class="msg msg-user">${escapeHtml(text)}</div>`;

  const typingEl = document.createElement("div");
  typingEl.className = "msg msg-agent";
  typingEl.innerHTML = "<p><em>AgriCredit Co-Pilot is reasoning and invoking tools...</em></p>";
  box.appendChild(typingEl);
  box.scrollTop = box.scrollHeight;
  sendBtn.disabled = true;

  try {
    const res = await fetch("/api/copilot/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ application_id: currentApplicationId, message: text }),
    });
    const data = await res.json();
    typingEl.remove();

    let deltaHtml = "";
    if (data.simulation_delta) {
      const sd = data.simulation_delta;
      const sign = sd.score_delta >= 0 ? "+" : "";
      deltaHtml = `
        <div class="sim-delta-card tabular-nums">
          <span><strong>Score:</strong> ${sd.original_score} → ${sd.simulated_score} (${sign}${sd.score_delta} pts)</span>
          <span><strong>Safe Limit:</strong> ${fmtINR(sd.original_limit_inr)} → ${fmtINR(sd.simulated_limit_inr)}</span>
        </div>`;
    }
    const toolsTag = (data.tools_used || []).length
      ? `<div class="msg-tools">Tools invoked: ${data.tools_used.join(" → ")}</div>`
      : "";
    box.innerHTML += `<div class="msg msg-agent">${renderMarkdownLite(data.reply)}${deltaHtml}${toolsTag}</div>`;
    box.scrollTop = box.scrollHeight;
  } finally {
    sendBtn.disabled = false;
  }
}

window.sendQuickPrompt = function (text) {
  askCopilot(text);
};

document.getElementById("copilot-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("copilot-input");
  const text = input.value;
  input.value = "";
  await askCopilot(text);
});

(async () => {
  await initMetadata();
  await refreshQueue(true);
  await refreshAnalyticsAndFairness();
  const initialHash = window.location.hash.replace("#", "");
  if (initialHash && VIEW_META[initialHash]) {
    navigateTo(initialHash);
  }
})();
