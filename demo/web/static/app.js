import {
  exportHifConfigPayload,
  importHifConfigData,
  initHifWorkbench,
  ISMCTS_BACKEND_LABELS,
  PPO_BACKEND_LABELS,
  refreshHifCatalog,
  refreshHifState,
  renderIsmctsEngineStatus,
  renderPpoEngineStatus,
} from "./hif_workbench.js";

const THEME_STORAGE_KEY = "gakumas-color-scheme";
const SVG_NS = "http://www.w3.org/2000/svg";
const DESKTOP_PARAMS = new URLSearchParams(window.location.search);
const IS_DESKTOP_MODE = DESKTOP_PARAMS.get("desktop") === "1";
const DESKTOP_TOKEN = (DESKTOP_PARAMS.get("token") || "").trim();

const SCENE_LABELS = {
  produce_schedule: "培育日程",
  card_reward: "三选一奖励",
  battle_turn: "战斗打牌",
  shop: "商店购买",
  popup: "确认弹窗",
  skip: "过场跳过",
  idle: "等待中",
};

const PIPELINE_ITEMS = [
  { id: "produce_schedule", label: "培育日程选择" },
  { id: "card_reward", label: "三选一选卡" },
  { id: "battle_turn", label: "战斗智能出牌" },
  { id: "shop", label: "商店与饮料筛选" },
  { id: "popup", label: "弹窗自动确认" },
];

const state = {
  full: null,
  activeView: "hif",
  lastFrameKey: "",
  showOverlay: true,
  refreshQueued: false,
  hifRefreshQueued: false,
  libraryCache: new Map(),
};

const els = {
  tablist: document.getElementById("instance-tablist"),
  btnAddInstance: document.getElementById("btn-add-instance"),
  headerModePill: document.getElementById("header-mode-pill"),
  headerEnginePill: document.getElementById("header-engine-pill"),
  btnThemeToggle: document.getElementById("btn-theme-toggle"),
  navButtons: Array.from(document.querySelectorAll(".nav-rail .nav-item")),
  views: {
    hif: document.getElementById("view-hif"),
    tasks: document.getElementById("view-tasks"),
    monitor: document.getElementById("view-monitor"),
    library: document.getElementById("view-library"),
    settings: document.getElementById("view-settings"),
  },
  cfgPlan: document.getElementById("cfg-plan"),
  cfgMode: document.getElementById("cfg-mode"),
  cfgTarget: document.getElementById("cfg-target"),
  cfgScenarioId: document.getElementById("cfg-scenario-id"),
  cfgWeek: document.getElementById("cfg-week"),
  btnJumpWeek: document.getElementById("btn-jump-week"),
  roadmapTitleSpan: document.getElementById("roadmap-title-span"),
  scenarioRoadmapList: document.getElementById("scenario-roadmap-list"),
  cfgPreset: document.getElementById("cfg-preset"),
  cfgEngineMode: document.getElementById("cfg-engine-mode"),
  cfgSteps: document.getElementById("cfg-steps"),
  cfgDelay: document.getElementById("cfg-delay"),
  chkOverlay: document.getElementById("chk-overlay"),
  chkAutoProgress: document.getElementById("chk-auto-progress"),
  chkFallbackMock: document.getElementById("chk-fallback-mock"),
  simStamina: document.getElementById("sim-stamina"),
  simGenki: document.getElementById("sim-genki"),
  simScore: document.getElementById("sim-score"),
  btnRefreshPreview: document.getElementById("btn-refresh-preview"),
  btnTestConn: document.getElementById("btn-test-conn"),
  btnApplyScenario: document.getElementById("btn-apply-scenario"),
  btnInjectBattle: document.getElementById("btn-inject-battle"),
  badgeScenario: document.getElementById("badge-scenario"),
  engineModeBadge: document.getElementById("engine-mode-badge"),
  kpiWeek: document.getElementById("kpi-week"),
  kpiScene: document.getElementById("kpi-scene"),
  kpiTurn: document.getElementById("kpi-turn"),
  kpiStamina: document.getElementById("kpi-stamina"),
  kpiGenki: document.getElementById("kpi-genki"),
  kpiScore: document.getElementById("kpi-score"),
  kpiLimits: document.getElementById("kpi-limits"),
  obsBuffsRow: document.getElementById("obs-buffs-row"),
  promptCode: document.getElementById("prompt-code"),
  runnerStatusPill: document.getElementById("runner-status-pill"),
  btnStep: document.getElementById("btn-step"),
  btnReset: document.getElementById("btn-reset"),
  btnToggleRun: document.getElementById("btn-toggle-run"),
  pipelineList: document.getElementById("pipeline-list"),
  decisionSourceTag: document.getElementById("decision-source-tag"),
  decisionMetrics: document.getElementById("decision-metrics"),
  decisionReason: document.getElementById("decision-reason"),
  actionCount: document.getElementById("action-count"),
  legalActionsList: document.getElementById("legal-actions-list"),
  liveDot: document.getElementById("live-dot"),
  liveBadge: document.getElementById("live-badge"),
  liveResolution: document.getElementById("live-resolution"),
  liveCanvasWrap: document.getElementById("live-canvas-wrap"),
  liveFrameImg: document.getElementById("live-frame-img"),
  liveOverlaySvg: document.getElementById("live-overlay-svg"),
  btnZoomFrame: document.getElementById("btn-zoom-frame"),
  logsContainer: document.getElementById("logs-container"),
  btnClearLogs: document.getElementById("btn-clear-logs"),
  monitorSummaryBadge: document.getElementById("monitor-summary-badge"),
  monitorZoom: document.getElementById("monitor-zoom"),
  btnMonitorRefresh: document.getElementById("btn-monitor-refresh"),
  monitorGrid: document.getElementById("monitor-grid"),
  libQuery: document.getElementById("lib-query"),
  libKind: document.getElementById("lib-kind"),
  libPlan: document.getElementById("lib-plan"),
  libCategoryWrap: document.getElementById("lib-category-wrap"),
  libCategory: document.getElementById("lib-category"),
  btnLibSearch: document.getElementById("btn-lib-search"),
  libCountLabel: document.getElementById("lib-count-label"),
  libraryGrid: document.getElementById("library-grid"),
  setMumuPath: document.getElementById("set-mumu-path"),
  setMumuIndex: document.getElementById("set-mumu-index"),
  setAdbHost: document.getElementById("set-adb-host"),
  setAdbPort: document.getElementById("set-adb-port"),
  setAdbRoot: document.getElementById("set-adb-root"),
  setWin32Title: document.getElementById("set-win32-title"),
  btnSaveConn: document.getElementById("btn-save-conn"),
  btnDiagMumu: document.getElementById("btn-diag-mumu"),
  btnDiagAdb: document.getElementById("btn-diag-adb"),
  diagAdbResult: document.getElementById("diag-adb-result"),
  setEngineMode: document.getElementById("set-engine-mode"),
  setPpoEpisodes: document.getElementById("set-ppo-episodes"),
  setPpoBackend: document.getElementById("set-ppo-backend"),
  setPpoBackendStatus: document.getElementById("set-ppo-backend-status"),
  setIsmctsSims: document.getElementById("set-ismcts-sims"),
  setIsmctsBackend: document.getElementById("set-ismcts-backend"),
  setIsmctsBackendStatus: document.getElementById("set-ismcts-backend-status"),
  btnSaveEngine: document.getElementById("btn-save-engine"),
  btnDiagEngine: document.getElementById("btn-diag-engine"),
  diagEngineResult: document.getElementById("diag-engine-result"),
  systemThemeStatus: document.getElementById("system-theme-status"),
  themeRadios: Array.from(document.querySelectorAll('input[name="theme-pref"]')),
  cardDetailDialog: document.getElementById("card-detail-dialog"),
  cardDialogTitle: document.getElementById("card-dialog-title"),
  dialogCardImg: document.getElementById("dialog-card-img"),
  dialogCardTags: document.getElementById("dialog-card-tags"),
  dialogCardDesc: document.getElementById("dialog-card-desc"),
  dialogCardDsl: document.getElementById("dialog-card-dsl"),
  frameZoomDialog: document.getElementById("frame-zoom-dialog"),
  zoomCanvasWrap: document.getElementById("zoom-canvas-wrap"),
  zoomFrameImg: document.getElementById("zoom-frame-img"),
  zoomOverlaySvg: document.getElementById("zoom-overlay-svg"),
  toastRegion: document.getElementById("toast-region"),
  desktopToolbar: document.getElementById("desktop-toolbar"),
  desktopPillMumu: document.getElementById("desktop-pill-mumu"),
  desktopPillRustPpo: document.getElementById("desktop-pill-rust-ppo"),
  desktopPillRustIsmcts: document.getElementById("desktop-pill-rust-ismcts"),
  btnDesktopImportJson: document.getElementById("btn-desktop-import-json"),
  btnDesktopExportJson: document.getElementById("btn-desktop-export-json"),
  btnDesktopOpenConfigs: document.getElementById("btn-desktop-open-configs"),
  btnDesktopOpenLogs: document.getElementById("btn-desktop-open-logs"),
  btnDesktopOpenDebug: document.getElementById("btn-desktop-open-debug"),
  envStatusSummary: document.getElementById("env-status-summary"),
  btnRefreshEnv: document.getElementById("btn-refresh-env"),
  btnRepairEnv: document.getElementById("btn-repair-env"),
  envRepairResult: document.getElementById("env-repair-result"),
  btnOpenUpdateDialog: document.getElementById("btn-open-update-dialog"),
  updateAvailDot: document.getElementById("update-avail-dot"),
  settingsUpdateSummary: document.getElementById("settings-update-summary"),
  setUpdateMirror: document.getElementById("set-update-mirror"),
  setUpdateGithubFallback: document.getElementById("set-update-github-fallback"),
  btnSaveUpdateConfig: document.getElementById("btn-save-update-config"),
  btnSettingsOpenUpdate: document.getElementById("btn-settings-open-update"),
  settingsUpdateResult: document.getElementById("settings-update-result"),
  hotUpdateDialog: document.getElementById("hot-update-dialog"),
  updLocalVer: document.getElementById("upd-local-ver"),
  updLocalMeta: document.getElementById("upd-local-meta"),
  updRemoteVer: document.getElementById("upd-remote-ver"),
  updRemoteMeta: document.getElementById("upd-remote-meta"),
  updFullInstallerBanner: document.getElementById("upd-full-installer-banner"),
  updFullInstallerText: document.getElementById("upd-full-installer-text"),
  updInstallerMirrorLink: document.getElementById("upd-installer-mirror-link"),
  updInstallerGithubLink: document.getElementById("upd-installer-github-link"),
  updChkDb: document.getElementById("upd-chk-db"),
  updLayerDbMeta: document.getElementById("upd-layer-db-meta"),
  updLayerDbBadge: document.getElementById("upd-layer-db-badge"),
  updChkAssets: document.getElementById("upd-chk-assets"),
  updLayerAssetsMeta: document.getElementById("upd-layer-assets-meta"),
  updLayerAssetsBadge: document.getElementById("upd-layer-assets-badge"),
  updChkCode: document.getElementById("upd-chk-code"),
  updLayerCodeMeta: document.getElementById("upd-layer-code-meta"),
  updLayerCodeBadge: document.getElementById("upd-layer-code-badge"),
  updChkWheel: document.getElementById("upd-chk-wheel"),
  updLayerWheelMeta: document.getElementById("upd-layer-wheel-meta"),
  updLayerWheelBadge: document.getElementById("upd-layer-wheel-badge"),
  updChangelogWrap: document.getElementById("upd-changelog-wrap"),
  updChangelogList: document.getElementById("upd-changelog-list"),
  updateProgressBar: document.getElementById("update-progress-bar"),
  updateProgressPct: document.getElementById("update-progress-pct"),
  updateStatusText: document.getElementById("update-status-text"),
  updMirrorInput: document.getElementById("upd-mirror-input"),
  updChkVerifyAll: document.getElementById("upd-chk-verify-all"),
  btnUpdateRollback: document.getElementById("btn-update-rollback"),
  btnUpdateCheck: document.getElementById("btn-update-check"),
  btnUpdateApply: document.getElementById("btn-update-apply"),
};

function showToast(msg) {
  const item = document.createElement("div");
  item.className = "toast-item";
  item.textContent = msg;
  els.toastRegion.appendChild(item);
  window.setTimeout(() => item.remove(), 3400);
}

async function apiGet(url) {
  const resp = await fetch(url, { cache: "no-store" });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status}`);
  }
  return resp.json();
}

async function apiPost(url, payload = {}) {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await resp.json();
  if (!resp.ok || data.ok === false) {
    throw new Error(data.error || data.message || `HTTP ${resp.status}`);
  }
  return data;
}

function buildDesktopHeaders(extra = {}) {
  const headers = { ...extra };
  if (DESKTOP_TOKEN) {
    headers["X-Desktop-Token"] = DESKTOP_TOKEN;
  }
  return headers;
}

async function desktopApiGet(url) {
  const resp = await fetch(url, {
    cache: "no-store",
    headers: buildDesktopHeaders(),
  });
  const data = await resp.json();
  if (!resp.ok || data.ok === false) {
    throw new Error(data.error || data.message || `HTTP ${resp.status}`);
  }
  return data;
}

async function desktopApiPost(url, payload = {}) {
  const resp = await fetch(url, {
    method: "POST",
    headers: buildDesktopHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  const data = await resp.json();
  if (!resp.ok || data.ok === false) {
    throw new Error(data.error || data.message || `HTTP ${resp.status}`);
  }
  return data;
}

/* ==================== Color Scheme Manager (per dark-mode-toggle) ==================== */
const darkMedia = window.matchMedia("(prefers-color-scheme: dark)");

function getSystemScheme() {
  return darkMedia.matches ? "dark" : "light";
}

function getStoredScheme() {
  try {
    const val = localStorage.getItem(THEME_STORAGE_KEY);
    return val === "light" || val === "dark" ? val : null;
  } catch (_) {
    return null;
  }
}

function applySchemePref(pref) {
  const meta = document.querySelector('meta[name="color-scheme"]');
  try {
    if (pref === "light" || pref === "dark") {
      localStorage.setItem(THEME_STORAGE_KEY, pref);
    } else {
      localStorage.removeItem(THEME_STORAGE_KEY);
    }
  } catch (_) {}
  if (meta) {
    meta.content = pref === "light" || pref === "dark" ? pref : "light dark";
  }
  syncThemeControls();
}

function syncThemeControls() {
  const stored = getStoredScheme();
  const sys = getSystemScheme();
  els.systemThemeStatus.textContent = sys === "dark" ? "当前深色" : "当前浅色";
  const radioTarget = stored || "system";
  for (const r of els.themeRadios) {
    r.checked = r.value === radioTarget;
  }
}

function toggleComfortTheme() {
  const sys = getSystemScheme();
  const rendered = getStoredScheme() ?? sys;
  const target = rendered === "dark" ? "light" : "dark";
  if (target === sys) {
    applySchemePref("system");
  } else {
    applySchemePref(target);
  }
}

darkMedia.addEventListener("change", syncThemeControls);
window.addEventListener("storage", (e) => {
  if (e.key === THEME_STORAGE_KEY) {
    const val = getStoredScheme();
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) meta.content = val ?? "light dark";
    syncThemeControls();
  }
});

/* ==================== Native Dialog Helpers ==================== */
function setupDialogs() {
  const custDialog = document.getElementById("hif-card-cust-dialog");
  for (const dialog of [els.cardDetailDialog, els.frameZoomDialog, custDialog, els.hotUpdateDialog].filter(Boolean)) {
    dialog.addEventListener("close", () => {
      dialog.returnValue = "";
    });
  }
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
      let pressedOutside = false;
      dialog.addEventListener("pointerdown", (e) => {
        pressedOutside = outside(e, dialog);
      });
      dialog.addEventListener("pointerup", (e) => {
        if (pressedOutside && outside(e, dialog)) {
          dialog.close();
        }
      });
    }
  }
}

function openCardDetailModal(item) {
  els.cardDialogTitle.textContent = item.name ? `${item.name} (#${item.id || item.card_id || item.drink_id || ""})` : "详情";
  const imgUrl = item.details_url || item.icon_url || "";
  if (imgUrl) {
    els.dialogCardImg.src = imgUrl;
    els.dialogCardImg.alt = item.name || "卡牌详情图片";
  } else {
    els.dialogCardImg.removeAttribute("src");
  }

  els.dialogCardTags.replaceChildren();
  const tags = [
    item.plan ? `职业: ${item.plan}` : null,
    item.rarity ? `稀有度: ${item.rarity}` : null,
    item.category ? `分类: ${item.category}` : null,
    item.type ? `类型: ${item.type}` : null,
    item.upgraded ? "+ 已强化" : null,
    item.limit_count ? `限 ${item.limit_count} 次` : null,
  ].filter(Boolean);

  for (const t of tags) {
    const span = document.createElement("span");
    span.className = "badge-mini";
    span.textContent = t;
    els.dialogCardTags.appendChild(span);
  }

  els.dialogCardDesc.textContent = item.description || item.dsl_summary || "无效果文本";
  const dslPayload = {
    id: item.id ?? item.card_id ?? item.drink_id,
    dsl_cost: item.dsl_cost ?? null,
    dsl_conditions: item.dsl_conditions ?? null,
    dsl_actions: item.dsl_actions ?? null,
  };
  els.dialogCardDsl.textContent = JSON.stringify(dslPayload, null, 2);
  els.cardDetailDialog.showModal();
}

/* ==================== Navigation & View Switching ==================== */
function switchView(viewName) {
  state.activeView = viewName;
  for (const btn of els.navButtons) {
    const isCurrent = btn.dataset.view === viewName;
    if (isCurrent) {
      btn.setAttribute("aria-current", "page");
    } else {
      btn.removeAttribute("aria-current");
    }
  }
  for (const [k, section] of Object.entries(els.views)) {
    section.hidden = k !== viewName;
  }
  if (viewName === "library" && els.libraryGrid.childElementCount === 0) {
    loadLibrary();
  }
  if (viewName === "monitor" && state.full) {
    renderMonitorGrid(state.full);
  }
  if (viewName === "settings") {
    refreshEngineConfig();
    refreshEnvStatus();
    refreshUpdateStatus();
  }
}

/* ==================== SVG Overlay Rendering ==================== */
function makeSvgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  return el;
}

function renderOverlayToSvg(svgEl, active, clickCoords) {
  svgEl.replaceChildren();
  const meta = active.frame_meta || { width: 1080, height: 1920 };
  const w = meta.width || 1080;
  const h = meta.height || 1920;
  svgEl.setAttribute("viewBox", `0 0 ${w} ${h}`);

  if (!state.showOverlay) {
    return;
  }

  const obs = active.observation;
  const dec = active.decision;
  const chosenBbox = (() => {
    if (!dec) return null;
    const match = (active.legal_actions || []).find((a) => a.choice_id === dec.choice_id);
    return match ? match.bbox : null;
  })();

  const drawBox = (bbox, color, label, isChosen = false) => {
    if (!bbox) return;
    const bw = Math.max(4, bbox.xmax - bbox.xmin);
    const bh = Math.max(4, bbox.ymax - bbox.ymin);
    const rect = makeSvgEl("rect", {
      x: bbox.xmin,
      y: bbox.ymin,
      width: bw,
      height: bh,
      rx: 10,
      fill: isChosen ? "rgba(239, 68, 68, 0.14)" : "none",
      stroke: isChosen ? "#ef4444" : color,
      "stroke-width": isChosen ? 8 : 5,
    });
    svgEl.appendChild(rect);

    if (label) {
      const bg = makeSvgEl("rect", {
        x: bbox.xmin,
        y: Math.max(2, bbox.ymin - 32),
        width: Math.min(bw + 40, Math.max(110, label.length * 16)),
        height: 30,
        rx: 6,
        fill: isChosen ? "#ef4444" : color,
      });
      const text = makeSvgEl("text", {
        x: bbox.xmin + 8,
        y: Math.max(22, bbox.ymin - 10),
        fill: "#ffffff",
        "font-size": 20,
        "font-weight": "bold",
      });
      text.textContent = label;
      svgEl.appendChild(bg);
      svgEl.appendChild(text);
    }
  };

  if (obs) {
    (obs.cards || []).forEach((c, idx) => {
      const isChosen = Boolean(
        chosenBbox && c.bbox && chosenBbox.xmin === c.bbox.xmin && chosenBbox.ymin === c.bbox.ymin
      );
      drawBox(c.bbox, "#3b82f6", `#${idx} ${c.name || c.card_id}`, isChosen);
    });
    (obs.drinks || []).forEach((d, idx) => {
      const isChosen = Boolean(
        chosenBbox && d.bbox && chosenBbox.xmin === d.bbox.xmin && chosenBbox.ymin === d.bbox.ymin
      );
      drawBox(d.bbox, "#10b981", `D${idx} ${d.name || d.drink_id}`, isChosen);
    });
    (obs.options || []).forEach((opt, idx) => {
      const isChosen = Boolean(
        chosenBbox && opt.bbox && chosenBbox.xmin === opt.bbox.xmin && chosenBbox.ymin === opt.bbox.ymin
      );
      drawBox(opt.bbox, "#f59e0b", `[${idx}] ${opt.name || "Option"}`, isChosen);
    });
  }

  if (chosenBbox && (!obs || ((obs.cards || []).length === 0 && (obs.options || []).length === 0))) {
    drawBox(chosenBbox, "#ef4444", `[${dec.choice_id}]`, true);
  }

  if (Array.isArray(clickCoords) && clickCoords.length === 2) {
    const [cx, cy] = clickCoords;
    svgEl.appendChild(
      makeSvgEl("circle", {
        cx,
        cy,
        r: 32,
        fill: "rgba(239, 68, 68, 0.22)",
        stroke: "#ef4444",
        "stroke-width": 5,
      })
    );
    svgEl.appendChild(
      makeSvgEl("line", {
        x1: cx - 44,
        y1: cy,
        x2: cx + 44,
        y2: cy,
        stroke: "#ffffff",
        "stroke-width": 4,
      })
    );
    svgEl.appendChild(
      makeSvgEl("line", {
        x1: cx,
        y1: cy - 44,
        x2: cx,
        y2: cy + 44,
        stroke: "#ffffff",
        "stroke-width": 4,
      })
    );
  }
}

/* ==================== Main State Renderers ==================== */
function renderTabs(full) {
  els.tablist.replaceChildren();
  const instances = full.instances || [];
  instances.forEach((inst, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.role = "tab";
    btn.className = "instance-tab";
    const selected = inst.id === full.active_id;
    btn.setAttribute("aria-selected", selected ? "true" : "false");
    btn.tabIndex = selected ? 0 : -1;
    btn.dataset.instanceId = inst.id;

    const dot = document.createElement("span");
    dot.className = inst.running ? "tab-dot tab-dot--running" : "tab-dot";
    const text = document.createElement("span");
    text.textContent = inst.name;
    btn.append(dot, text);

    btn.addEventListener("click", async () => {
      if (inst.id !== full.active_id) {
        await apiPost("/api/instance/select", { instance_id: inst.id });
        await refreshState();
      }
    });

    btn.addEventListener("keydown", async (e) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
      e.preventDefault();
      let nextIdx = idx;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % instances.length;
      if (e.key === "ArrowLeft") nextIdx = (idx - 1 + instances.length) % instances.length;
      if (e.key === "Home") nextIdx = 0;
      if (e.key === "End") nextIdx = instances.length - 1;
      const target = instances[nextIdx];
      await apiPost("/api/instance/select", { instance_id: target.id });
      await refreshState();
      const targetEl = els.tablist.querySelector(`[data-instance-id="${target.id}"]`);
      if (targetEl) targetEl.focus();
    });

    els.tablist.appendChild(btn);
  });
}

function renderPipeline(active) {
  els.pipelineList.replaceChildren();
  const currentScene = active.observation ? active.observation.scene_type : "idle";
  const enabledMap = active.config.tasks_enabled || {};
  for (const item of PIPELINE_ITEMS) {
    const li = document.createElement("li");
    const label = document.createElement("label");
    label.className = "pipeline-step";
    if (currentScene === item.id) {
      label.classList.add("is-active-scene");
    }
    const chk = document.createElement("input");
    chk.type = "checkbox";
    chk.checked = enabledMap[item.id] !== false;
    chk.addEventListener("change", () => {
      apiPost("/api/config", {
        instance_id: active.id,
        tasks_enabled: { [item.id]: chk.checked },
      }).catch((err) => showToast(`保存失败: ${err.message}`));
    });
    const span = document.createElement("span");
    span.textContent = item.label;
    label.append(chk, span);
    li.appendChild(label);
    els.pipelineList.appendChild(li);
  }
}

function renderLegalActions(active) {
  const actions = active.legal_actions || [];
  const chosenId = active.decision ? active.decision.choice_id : null;
  els.actionCount.textContent = String(actions.length);
  els.legalActionsList.replaceChildren();

  if (actions.length === 0) {
    const empty = document.createElement("li");
    empty.className = "muted-note";
    empty.textContent = "暂无合法动作（请点击抓取预览或单步执行）";
    els.legalActionsList.appendChild(empty);
    return;
  }

  for (const act of actions) {
    const li = document.createElement("li");
    li.className = "action-item";
    if (chosenId !== null && act.choice_id === chosenId) {
      li.classList.add("is-chosen");
    }

    const thumbWrap = document.createElement("div");
    thumbWrap.className = "action-thumb-wrap";
    if (act.icon_url) {
      const img = document.createElement("img");
      img.src = act.icon_url;
      img.alt = act.description;
      img.width = 48;
      img.height = 48;
      thumbWrap.appendChild(img);
    } else {
      const idText = document.createElement("span");
      idText.className = "action-fallback-id";
      idText.textContent = `#${act.choice_id}`;
      thumbWrap.appendChild(idText);
    }

    const mainCol = document.createElement("div");
    mainCol.className = "action-main";
    const titleLine = document.createElement("div");
    titleLine.className = "action-title-line";
    const idxTag = document.createElement("span");
    idxTag.className = "badge-mini";
    idxTag.textContent = `[${act.choice_id}] ${act.action_type}`;
    titleLine.appendChild(idxTag);
    if (chosenId !== null && act.choice_id === chosenId) {
      const pickTag = document.createElement("span");
      pickTag.className = "badge-mini";
      pickTag.textContent = "已选择";
      titleLine.appendChild(pickTag);
    }

    const descEl = document.createElement("div");
    descEl.className = "action-desc-text";
    descEl.textContent = act.description;
    mainCol.append(titleLine, descEl);

    const rightCol = document.createElement("div");
    const payload = act.payload || {};
    if (payload.card_id || payload.drink_id) {
      const infoBtn = document.createElement("button");
      infoBtn.type = "button";
      infoBtn.className = "btn-secondary btn-compact";
      infoBtn.textContent = "详情";
      infoBtn.addEventListener("click", async () => {
        const obs = active.observation || {};
        const matched =
          (obs.cards || []).find((c) => c.card_id === payload.card_id) ||
          (obs.drinks || []).find((d) => d.drink_id === payload.drink_id) ||
          (obs.options || []).find((o) => o.card_id === payload.card_id || o.drink_id === payload.drink_id);
        if (matched) {
          openCardDetailModal(matched);
          return;
        }
        openCardDetailModal({
          name: act.description,
          id: payload.card_id || payload.drink_id,
          icon_url: act.icon_url,
          details_url: act.details_url,
        });
      });
      rightCol.appendChild(infoBtn);
    }

    li.append(thumbWrap, mainCol, rightCol);
    els.legalActionsList.appendChild(li);
  }
}

function renderLogs(active) {
  els.logsContainer.replaceChildren();
  const logs = active.logs || [];
  if (logs.length === 0) {
    const empty = document.createElement("div");
    empty.className = "muted-note";
    empty.textContent = "日志空闲中...";
    els.logsContainer.appendChild(empty);
    return;
  }
  for (const log of logs.slice().reverse()) {
    const row = document.createElement("div");
    row.className = "log-line";
    const t = document.createElement("span");
    t.className = "log-time";
    t.textContent = `[${log.time}]`;
    const tag = document.createElement("span");
    tag.className = `log-tag log-tag--${log.level}`;
    tag.textContent = `[${String(log.level || "info").toUpperCase()}]`;
    const msg = document.createElement("span");
    msg.textContent = log.message;
    row.append(t, tag, msg);
    els.logsContainer.appendChild(row);
  }
}

function renderMonitorGrid(full) {
  els.monitorGrid.replaceChildren();
  const monitors = full.monitors || [];
  const runningCount = monitors.filter((m) => m.running).length;
  if (els.monitorSummaryBadge) {
    els.monitorSummaryBadge.textContent = `${monitors.length} 实例 · ${runningCount} 运行中`;
  }
  for (const m of monitors) {
    const card = document.createElement("article");
    card.className = "glass-card monitor-card";

    const head = document.createElement("div");
    head.className = "panel-header";
    const title = document.createElement("strong");
    title.textContent = m.name;
    const badge = document.createElement("span");
    badge.className = "panel-badge";
    badge.textContent = m.running ? "RUNNING" : `${m.mode.toUpperCase()} · ${m.plan}`;
    head.append(title, badge);

    const img = document.createElement("img");
    img.className = "monitor-thumb";
    img.src = `/api/frame?instance_id=${encodeURIComponent(m.id)}&seq=${m.frame_seq}`;
    img.alt = `${m.name} 实时监视截图`;
    img.width = m.frame_meta.width || 1080;
    img.height = m.frame_meta.height || 1920;

    const metaLine = document.createElement("div");
    metaLine.className = "muted-note";
    metaLine.textContent = `场景: ${SCENE_LABELS[m.scene_type] || m.scene_type} | 回合 ${m.turn} | 体力 ${m.stamina}/${m.max_stamina} | 分数 ${m.score}`;

    const reasonLine = document.createElement("div");
    reasonLine.className = "decision-reason";
    reasonLine.textContent = m.last_choice !== null ? `[${m.last_choice}] (${m.last_source}) ${m.last_reason}` : m.last_reason;

    const switchBtn = document.createElement("button");
    switchBtn.type = "button";
    switchBtn.className = "btn-secondary btn-compact";
    switchBtn.textContent = m.id === full.active_id ? "当前正在编辑" : "切换到此实例";
    switchBtn.addEventListener("click", async () => {
      await apiPost("/api/instance/select", { instance_id: m.id });
      switchView("tasks");
      await refreshState();
    });

    card.append(head, img, metaLine, reasonLine, switchBtn);
    els.monitorGrid.appendChild(card);
  }
}

function renderScenarioRoadmap(active) {
  const roadmap = active.scenario_roadmap;
  if (!roadmap || !Array.isArray(roadmap.weeks)) return;
  const obs = active.observation;
  const currentW = (obs && obs.week) || active.config.current_week || 1;

  if (els.roadmapTitleSpan) {
    els.roadmapTitleSpan.textContent = `${roadmap.short_name} · 当前第${currentW}周`;
  }

  if (els.cfgWeek && document.activeElement !== els.cfgWeek) {
    els.cfgWeek.replaceChildren();
    for (const w of roadmap.weeks) {
      const opt = document.createElement("option");
      opt.value = String(w.week);
      opt.textContent = w.title;
      els.cfgWeek.appendChild(opt);
    }
    els.cfgWeek.value = String(currentW);
  }

  if (els.scenarioRoadmapList) {
    els.scenarioRoadmapList.replaceChildren();
    for (const w of roadmap.weeks) {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "roadmap-item-btn";
      if (w.week === currentW) {
        btn.classList.add("is-current-week");
      }
      const leftSpan = document.createElement("span");
      leftSpan.textContent = w.title;
      const rightSpan = document.createElement("span");
      rightSpan.className = "badge-mini";
      rightSpan.textContent = SCENE_LABELS[w.scene_type] || w.scene_type;
      btn.append(leftSpan, rightSpan);
      btn.addEventListener("click", async () => {
        await apiPost("/api/scenario", {
          scenario_id: roadmap.scenario_id,
          scenario_preset: "hajime_regular",
          week: w.week,
          plan: els.cfgPlan.value,
        });
        await refreshState();
        showToast(`已切换至: ${w.title}`);
      });
      li.appendChild(btn);
      els.scenarioRoadmapList.appendChild(li);
    }
  }
}

function renderActiveInstance(full) {
  const active = full.active;
  const cfg = active.config;

  // Header status pills
  els.headerModePill.textContent = `${cfg.mode.toUpperCase()} · ${cfg.plan.toUpperCase()}`;
  els.headerEnginePill.textContent =
    cfg.engine_mode === "hybrid" ? "本地引擎 · PPO+ISMCTS" : "本地引擎 · 启发式规则";

  // Top & Left config inputs (only overwrite when not actively focused)
  if (document.activeElement !== els.cfgPlan) els.cfgPlan.value = cfg.plan;
  if (document.activeElement !== els.cfgMode) els.cfgMode.value = cfg.mode;
  if (document.activeElement !== els.cfgTarget) {
    if (cfg.mode === "win32") {
      els.cfgTarget.value = cfg.win32_title;
    } else if (cfg.mode === "mumu_ipc") {
      els.cfgTarget.value = String(cfg.mumu_instance_index ?? 0);
    } else {
      els.cfgTarget.value = `${cfg.adb_host}:${cfg.adb_port}`;
    }
  }
  if (els.cfgScenarioId && document.activeElement !== els.cfgScenarioId) {
    els.cfgScenarioId.value = cfg.scenario_id || "hajime_regular";
  }
  if (document.activeElement !== els.cfgPreset) els.cfgPreset.value = cfg.scenario_preset;
  if (els.cfgEngineMode && document.activeElement !== els.cfgEngineMode) {
    els.cfgEngineMode.value = cfg.engine_mode || "heuristic";
  }
  if (document.activeElement !== els.cfgSteps) els.cfgSteps.value = String(cfg.steps);
  if (document.activeElement !== els.cfgDelay) els.cfgDelay.value = String(cfg.delay);
  els.chkAutoProgress.checked = Boolean(cfg.auto_progress);
  els.chkFallbackMock.checked = Boolean(cfg.fallback_to_mock);
  els.badgeScenario.textContent = `${(cfg.scenario_id || "hajime").toUpperCase()} · W${cfg.current_week || 1}`;

  renderScenarioRoadmap(active);

  // Settings view fields
  if (els.setMumuPath && document.activeElement !== els.setMumuPath) els.setMumuPath.value = cfg.mumu_path || "";
  if (els.setMumuIndex && document.activeElement !== els.setMumuIndex) els.setMumuIndex.value = String(cfg.mumu_instance_index ?? 0);
  if (document.activeElement !== els.setAdbHost) els.setAdbHost.value = cfg.adb_host;
  if (document.activeElement !== els.setAdbPort) els.setAdbPort.value = String(cfg.adb_port);
  if (document.activeElement !== els.setAdbRoot) els.setAdbRoot.value = cfg.adb_root_pwd;
  if (document.activeElement !== els.setWin32Title) els.setWin32Title.value = cfg.win32_title;
  if (els.setEngineMode && document.activeElement !== els.setEngineMode) {
    els.setEngineMode.value = cfg.engine_mode || "heuristic";
  }
  if (els.setPpoEpisodes && document.activeElement !== els.setPpoEpisodes) {
    els.setPpoEpisodes.value = String(cfg.ppo_episodes || 400);
  }
  if (els.setPpoBackend && document.activeElement !== els.setPpoBackend) {
    els.setPpoBackend.value = cfg.ppo_backend || "auto";
  }
  renderPpoEngineStatus(
    els.setPpoBackendStatus,
    active.ppo_engine || full.ppo_engine || null,
    cfg.ppo_backend || "auto"
  );
  if (els.setIsmctsSims && document.activeElement !== els.setIsmctsSims) {
    els.setIsmctsSims.value = String(cfg.ismcts_sims || 32);
  }
  if (els.setIsmctsBackend && document.activeElement !== els.setIsmctsBackend) {
    els.setIsmctsBackend.value = cfg.ismcts_backend || "auto";
  }
  renderIsmctsEngineStatus(
    els.setIsmctsBackendStatus,
    active.ppo_engine || full.ppo_engine || null,
    cfg.ismcts_backend || "auto"
  );

  // Runner state & Start/Stop shimmer button
  els.runnerStatusPill.textContent = active.running ? `RUNNING · STEP ${active.step_count}` : `IDLE · STEP ${active.step_count}`;
  const runLabel = els.btnToggleRun.querySelector(".btn-run-label");
  if (active.running) {
    els.btnToggleRun.classList.add("is-running");
    if (runLabel) runLabel.textContent = "⏹ 停止任务";
    els.btnStep.disabled = true;
  } else {
    els.btnToggleRun.classList.remove("is-running");
    if (runLabel) runLabel.textContent = "▶ 开始任务";
    els.btnStep.disabled = false;
  }

  // Observation & state summary (100% local offline)
  if (els.engineModeBadge) {
    els.engineModeBadge.textContent = cfg.engine_mode === "hybrid" ? "PPO+ISMCTS · 零外网" : "纯本地 · 零外网";
    els.engineModeBadge.className = "token-pill token-pill--ok";
  }
  els.promptCode.textContent = active.prompt_text || "等待抓取观测画面...";

  // KPI Grid (context-aware by scene_type)
  const obs = active.observation;
  if (obs) {
    if (els.kpiWeek) {
      els.kpiWeek.textContent = `第${obs.week || cfg.current_week || 1}/${obs.total_weeks || 13}周`;
    }
    els.kpiScene.textContent = SCENE_LABELS[obs.scene_type] || obs.scene_type;
    if (obs.scene_type === "battle_turn") {
      els.kpiTurn.textContent = `${obs.turn} (剩${obs.turns_remaining})`;
      els.kpiStamina.textContent = `${obs.stamina}/${obs.max_stamina}`;
      els.kpiGenki.textContent = String(obs.genki);
      els.kpiScore.textContent = String(obs.score);
    } else if (obs.scene_type === "produce_schedule") {
      els.kpiTurn.textContent = "培育阶段";
      els.kpiStamina.textContent = `${obs.stamina}/${obs.max_stamina}`;
      els.kpiGenki.textContent = "—";
      els.kpiScore.textContent = `日程 ×${(obs.options || []).length}`;
    } else {
      els.kpiTurn.textContent = "非战斗";
      els.kpiStamina.textContent = "—";
      els.kpiGenki.textContent = "—";
      els.kpiScore.textContent = `选项 ×${(obs.options || []).length}`;
    }
  } else {
    els.kpiScene.textContent = "—";
    els.kpiTurn.textContent = "—";
    els.kpiStamina.textContent = "—";
    els.kpiGenki.textContent = "—";
    els.kpiScore.textContent = "—";
  }
  const limitCount = ((active.tracker || {}).played_limit_cards || []).length;
  els.kpiLimits.textContent = String(limitCount);

  els.obsBuffsRow.replaceChildren();
  if (obs && obs.buffs) {
    for (const [bk, bv] of Object.entries(obs.buffs)) {
      if (bv > 0) {
        const chip = document.createElement("span");
        chip.className = "buff-chip";
        chip.textContent = `${bk}: ${bv}`;
        els.obsBuffsRow.appendChild(chip);
      }
    }
  }

  // Latest decision banner
  const dec = active.decision;
  if (dec) {
    els.decisionSourceTag.textContent = dec.source.toUpperCase();
    els.decisionSourceTag.className =
      dec.source === "rule_skip"
        ? "source-pill source-pill--rule"
        : "source-pill source-pill--local";
    els.decisionMetrics.textContent = `选择 [${dec.choice_id}] · 耗时 ${Math.round(dec.latency_ms)}ms`;
    els.decisionReason.textContent = dec.reason || "";
  } else if (active.last_error) {
    els.decisionSourceTag.textContent = "ERROR";
    els.decisionSourceTag.className = "source-pill source-pill--rule";
    els.decisionMetrics.textContent = "执行异常";
    els.decisionReason.textContent = active.last_error;
  } else {
    els.decisionSourceTag.textContent = "READY";
    els.decisionSourceTag.className = "source-pill";
    els.decisionMetrics.textContent = "点击「单步执行」或「开始任务」驱动闭环";
    els.decisionReason.textContent = "等待当前步骤决策输出...";
  }

  renderPipeline(active);
  renderLegalActions(active);
  renderLogs(active);

  // Live frame & SVG coordinate overlay sync
  const meta = active.frame_meta || { width: 1080, height: 1920 };
  const fSource = active.frame_source || cfg.mode;
  if (active.running) {
    els.liveBadge.textContent = "RUNNING";
    if (els.liveDot) els.liveDot.className = "live-dot";
  } else if (fSource === "disconnected") {
    els.liveBadge.textContent = `${cfg.mode.toUpperCase()} 未连接`;
    if (els.liveDot) els.liveDot.className = "live-dot live-dot--offline";
  } else if (String(fSource).endsWith("_fallback")) {
    els.liveBadge.textContent = `${cfg.mode.toUpperCase()} (MOCK 回退)`;
    if (els.liveDot) els.liveDot.className = "live-dot live-dot--warn";
  } else {
    els.liveBadge.textContent = `${String(fSource).toUpperCase()} LIVE`;
    if (els.liveDot) els.liveDot.className = "live-dot";
  }
  els.liveResolution.textContent = `${meta.width}×${meta.height}`;
  els.liveCanvasWrap.style.setProperty("--frame-aspect", `${meta.width} / ${meta.height}`);
  els.zoomCanvasWrap.style.setProperty("--frame-aspect", `${meta.width} / ${meta.height}`);

  const frameKey = `${active.id}:${active.frame_seq}`;
  if (frameKey !== state.lastFrameKey) {
    state.lastFrameKey = frameKey;
    const url = `/api/frame?instance_id=${encodeURIComponent(active.id)}&seq=${active.frame_seq}`;
    els.liveFrameImg.src = url;
    els.liveFrameImg.width = meta.width;
    els.liveFrameImg.height = meta.height;
    els.zoomFrameImg.src = url;
    els.zoomFrameImg.width = meta.width;
    els.zoomFrameImg.height = meta.height;
  }

  renderOverlayToSvg(els.liveOverlaySvg, active, active.click_coords);
  renderOverlayToSvg(els.zoomOverlaySvg, active, active.click_coords);
}

async function refreshState() {
  try {
    const data = await apiGet("/api/state");
    state.full = data;
    renderTabs(data);
    renderActiveInstance(data);
    if (state.activeView === "monitor") {
      renderMonitorGrid(data);
    }
  } catch (err) {
    showToast(`状态同步失败: ${err.message}`);
  }
}

async function refreshEngineConfig() {
  try {
    const activeId = state.full?.active_id;
    const url = activeId
      ? `/api/config?instance_id=${encodeURIComponent(activeId)}`
      : "/api/config";
    const data = await apiGet(url);
    const cfg = data?.config || {};
    if (els.setEngineMode && document.activeElement !== els.setEngineMode && cfg.engine_mode) {
      els.setEngineMode.value = cfg.engine_mode;
    }
    if (els.setPpoEpisodes && document.activeElement !== els.setPpoEpisodes && cfg.ppo_episodes != null) {
      els.setPpoEpisodes.value = String(cfg.ppo_episodes);
    }
    if (els.setPpoBackend && document.activeElement !== els.setPpoBackend) {
      els.setPpoBackend.value = cfg.ppo_backend || "auto";
    }
    if (els.setIsmctsSims && document.activeElement !== els.setIsmctsSims && cfg.ismcts_sims != null) {
      els.setIsmctsSims.value = String(cfg.ismcts_sims);
    }
    if (els.setIsmctsBackend && document.activeElement !== els.setIsmctsBackend) {
      els.setIsmctsBackend.value = cfg.ismcts_backend || "auto";
    }
    if (data && "ppo_engine" in data) {
      renderPpoEngineStatus(els.setPpoBackendStatus, data.ppo_engine, cfg.ppo_backend || "auto");
      renderIsmctsEngineStatus(els.setIsmctsBackendStatus, data.ppo_engine, cfg.ismcts_backend || "auto");
    }
  } catch (_) {
    // Non-fatal: /api/state also keeps settings synced.
  }
}

function scheduleRefresh() {
  if (state.refreshQueued) return;
  state.refreshQueued = true;
  window.setTimeout(async () => {
    state.refreshQueued = false;
    await refreshState();
  }, 80);
}

/* ==================== Library Explorer ==================== */
async function loadLibrary() {
  const kind = els.libKind.value;
  const plan = els.libPlan.value;
  const category = els.libCategory.value;
  const q = els.libQuery.value.trim();

  els.libCategoryWrap.hidden = kind === "drinks";
  els.libCountLabel.textContent = "检索本地数据库中...";
  try {
    const endpoint =
      kind === "drinks"
        ? `/api/library/drinks?plan=${encodeURIComponent(plan)}&q=${encodeURIComponent(q)}&limit=100`
        : `/api/library/cards?plan=${encodeURIComponent(plan)}&category=${encodeURIComponent(category)}&q=${encodeURIComponent(q)}&limit=1200`;
    const data = await apiGet(endpoint);
    els.libCountLabel.textContent = `共匹配 ${data.total} 项（已展示 ${data.items.length} 项）`;
    els.libraryGrid.replaceChildren();

    for (const item of data.items) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "glass-card lib-item-card";

      const head = document.createElement("div");
      head.className = "lib-item-head";
      if (item.icon_url) {
        const img = document.createElement("img");
        img.className = "lib-item-icon";
        img.src = item.icon_url;
        img.alt = item.name || "";
        img.loading = "lazy";
        img.width = 56;
        img.height = 56;
        head.appendChild(img);
      }

      const titleCol = document.createElement("div");
      const title = document.createElement("h2");
      title.className = "lib-item-title";
      title.textContent = item.name || `#${item.id}`;
      const sub = document.createElement("span");
      sub.className = "muted-note";
      sub.textContent = `${item.plan || "common"} · ${item.rarity || ""}${item.upgraded ? " · +" : ""}`;
      titleCol.append(title, sub);
      head.appendChild(titleCol);

      const desc = document.createElement("p");
      desc.className = "lib-item-desc";
      desc.textContent = item.description || "";

      btn.append(head, desc);
      btn.addEventListener("click", () => openCardDetailModal(item));
      els.libraryGrid.appendChild(btn);
    }
  } catch (err) {
    els.libCountLabel.textContent = `加载失败: ${err.message}`;
  }
}

/* ==================== Event Bindings & SSE ==================== */
function bindEvents() {
  els.btnThemeToggle.addEventListener("click", toggleComfortTheme);
  for (const r of els.themeRadios) {
    r.addEventListener("change", () => {
      if (r.checked) applySchemePref(r.value);
    });
  }

  for (const btn of els.navButtons) {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  }

  els.btnAddInstance.addEventListener("click", async () => {
    const plan = els.cfgPlan.value || "sense";
    await apiPost("/api/instance/create", { plan });
    await refreshState();
    showToast("已新建独立配置实例");
  });

  const pushToolbarConfig = async () => {
    const mode = els.cfgMode.value;
    const payload = {
      plan: els.cfgPlan.value,
      mode,
      scenario_id: els.cfgScenarioId ? els.cfgScenarioId.value : "hajime_regular",
      current_week: els.cfgWeek ? Number(els.cfgWeek.value || 1) : 1,
      scenario_preset: els.cfgPreset.value,
      engine_mode: els.cfgEngineMode ? els.cfgEngineMode.value : "heuristic",
      steps: Number(els.cfgSteps.value || 5),
      delay: Number(els.cfgDelay.value || 0.5),
      auto_progress: els.chkAutoProgress.checked,
      fallback_to_mock: els.chkFallbackMock.checked,
    };
    const rawTarget = els.cfgTarget.value.trim();
    if (mode === "win32") {
      payload.win32_title = rawTarget;
    } else if (mode === "mumu_ipc") {
      const idxParsed = Number.parseInt(rawTarget, 10);
      if (!Number.isNaN(idxParsed) && idxParsed >= 0) {
        payload.mumu_instance_index = idxParsed;
      } else if (rawTarget) {
        payload.mumu_path = rawTarget;
      }
    } else if (rawTarget.includes(":")) {
      const [h, p] = rawTarget.split(":");
      payload.adb_host = h.trim();
      if (Number(p) > 0) payload.adb_port = Number(p);
    } else if (rawTarget) {
      payload.adb_host = rawTarget;
    }
    try {
      await apiPost("/api/config", payload);
      await refreshState();
    } catch (err) {
      showToast(`配置应用失败: ${err.message}`);
    }
  };

  for (const ctrl of [
    els.cfgPlan,
    els.cfgMode,
    els.cfgPreset,
    els.cfgEngineMode,
    els.cfgSteps,
    els.cfgDelay,
    els.chkAutoProgress,
    els.chkFallbackMock,
  ].filter(Boolean)) {
    ctrl.addEventListener("change", pushToolbarConfig);
  }
  els.cfgTarget.addEventListener("change", pushToolbarConfig);

  els.chkOverlay.addEventListener("change", () => {
    state.showOverlay = els.chkOverlay.checked;
    if (state.full) {
      const active = state.full.active;
      renderOverlayToSvg(els.liveOverlaySvg, active, active.click_coords);
      renderOverlayToSvg(els.zoomOverlaySvg, active, active.click_coords);
    }
  });

  if (els.cfgScenarioId) {
    els.cfgScenarioId.addEventListener("change", async () => {
      await apiPost("/api/scenario", {
        scenario_id: els.cfgScenarioId.value,
        scenario_preset: "hajime_regular",
        week: 1,
        plan: els.cfgPlan.value,
      });
      await refreshState();
      showToast(`已切换剧本: ${els.cfgScenarioId.value}`);
    });
  }

  if (els.btnJumpWeek) {
    els.btnJumpWeek.addEventListener("click", async () => {
      const targetWeek = Number((els.cfgWeek && els.cfgWeek.value) || 1);
      await apiPost("/api/scenario", {
        scenario_id: els.cfgScenarioId ? els.cfgScenarioId.value : "hajime_regular",
        scenario_preset: "hajime_regular",
        week: targetWeek,
        plan: els.cfgPlan.value,
      });
      await refreshState();
      showToast(`已跳转至第 ${targetWeek} 周`);
    });
  }

  els.btnApplyScenario.addEventListener("click", async () => {
    try {
      await apiPost("/api/scenario", {
        plan: els.cfgPlan.value,
        scenario_id: els.cfgScenarioId ? els.cfgScenarioId.value : "hajime_regular",
        week: els.cfgWeek ? Number(els.cfgWeek.value || 1) : 1,
        scenario_preset: els.cfgPreset.value,
      });
      await refreshState();
      showToast(`已注入场景: ${els.cfgPreset.value}`);
    } catch (err) {
      showToast(`注入失败: ${err.message}`);
    }
  });

  els.btnInjectBattle.addEventListener("click", async () => {
    try {
      await apiPost("/api/scenario", {
        plan: els.cfgPlan.value,
        scenario_preset: "battle_turn",
        battle_overrides: {
          stamina: Number(els.simStamina.value || 22),
          genki: Number(els.simGenki.value || 0),
          score: Number(els.simScore.value || 0),
        },
      });
      await refreshState();
      showToast("已按自定义数值生成战斗合成帧");
    } catch (err) {
      showToast(`注入战斗帧失败: ${err.message}`);
    }
  });

  els.btnRefreshPreview.addEventListener("click", async () => {
    const origText = els.btnRefreshPreview.textContent;
    els.btnRefreshPreview.disabled = true;
    els.btnRefreshPreview.textContent = "抓取中...";
    try {
      const res = await apiPost("/api/preview");
      if (res.frame_source && String(res.frame_source).endsWith("_fallback")) {
        showToast("实机不可达，已自动回退至 Mock 合成帧");
      } else {
        showToast("已刷新当前预览帧与合法动作");
      }
    } catch (err) {
      showToast(`预览抓取失败: ${err.message}`);
    } finally {
      els.btnRefreshPreview.disabled = false;
      els.btnRefreshPreview.textContent = origText;
      await refreshState();
    }
  });

  els.btnTestConn.addEventListener("click", async () => {
    const origText = els.btnTestConn.textContent;
    els.btnTestConn.disabled = true;
    els.btnTestConn.textContent = "探测中...";
    try {
      if (els.cfgMode.value === "mumu_ipc") {
        const rawTarget = els.cfgTarget.value.trim();
        const idxParsed = Number.parseInt(rawTarget, 10);
        const resp = await fetch("/api/test-mumu-ipc", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            mumu_path: els.setMumuPath ? els.setMumuPath.value.trim() : "",
            mumu_instance_index: Number.isNaN(idxParsed)
              ? Number((els.setMumuIndex && els.setMumuIndex.value) || 0)
              : idxParsed,
          }),
        });
        const res = await resp.json();
        showToast(res.message || (res.ok ? "MuMu IPC 连接成功" : "MuMu IPC 连接失败"));
        return;
      }
      let host = els.setAdbHost.value.trim();
      let port = Number(els.setAdbPort.value || 5555);
      const rawTarget = els.cfgTarget.value.trim();
      if (els.cfgMode.value !== "win32" && rawTarget) {
        if (rawTarget.includes(":")) {
          const [h, p] = rawTarget.split(":");
          if (h.trim()) host = h.trim();
          if (Number(p) > 0) port = Number(p);
        } else {
          host = rawTarget;
        }
      }
      const resp = await fetch("/api/test-adb", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          adb_host: host,
          adb_port: port,
          adb_root_pwd: els.setAdbRoot.value,
        }),
      });
      const res = await resp.json();
      showToast(res.message || (res.ok ? "连接成功" : "连接失败"));
    } catch (err) {
      showToast(`连接探测失败: ${err.message}`);
    } finally {
      els.btnTestConn.disabled = false;
      els.btnTestConn.textContent = origText;
    }
  });

  els.btnStep.addEventListener("click", async () => {
    els.btnStep.disabled = true;
    try {
      await apiPost("/api/step");
      await refreshState();
    } catch (err) {
      showToast(`单步执行失败: ${err.message}`);
    } finally {
      els.btnStep.disabled = false;
    }
  });

  els.btnReset.addEventListener("click", async () => {
    await apiPost("/api/reset");
    await refreshState();
    showToast("已重设状态追踪与控制器");
  });

  els.btnToggleRun.addEventListener("click", async () => {
    const running = state.full && state.full.active && state.full.active.running;
    try {
      if (running) {
        await apiPost("/api/stop");
        showToast("正在停止任务...");
      } else {
        await pushToolbarConfig();
        await apiPost("/api/start");
        showToast("已启动自动任务队列");
      }
      await refreshState();
    } catch (err) {
      showToast(`操作失败: ${err.message}`);
    }
  });

  els.btnZoomFrame.addEventListener("click", () => {
    els.frameZoomDialog.showModal();
  });

  els.btnClearLogs.addEventListener("click", async () => {
    await apiPost("/api/logs/clear");
    await refreshState();
  });

  els.monitorZoom.addEventListener("input", () => {
    els.monitorGrid.style.setProperty("--monitor-card-w", `${els.monitorZoom.value}px`);
  const zoomOut = document.getElementById("monitor-zoom-value");
  if (zoomOut) zoomOut.textContent = `${els.monitorZoom.value}px`;
  });

  els.btnMonitorRefresh.addEventListener("click", async () => {
    await apiPost("/api/preview", { all: true });
    await refreshState();
  });

  els.btnLibSearch.addEventListener("click", loadLibrary);
  for (const el of [els.libKind, els.libPlan, els.libCategory]) {
    el.addEventListener("change", loadLibrary);
  }
  els.libQuery.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      loadLibrary();
    }
  });

  els.btnSaveConn.addEventListener("click", async () => {
    try {
      await apiPost("/api/config", {
        mumu_path: els.setMumuPath ? els.setMumuPath.value.trim() : "",
        mumu_instance_index: Number((els.setMumuIndex && els.setMumuIndex.value) || 0),
        adb_host: els.setAdbHost.value.trim(),
        adb_port: Number(els.setAdbPort.value || 5555),
        adb_root_pwd: els.setAdbRoot.value.trim(),
        win32_title: els.setWin32Title.value,
      });
      await refreshState();
      showToast("控制器连接参数已保存");
    } catch (err) {
      showToast(`保存失败: ${err.message}`);
    }
  });

  if (els.btnDiagMumu) {
    els.btnDiagMumu.addEventListener("click", async () => {
      els.diagAdbResult.textContent = "正在探测 MuMu IPC 连接...";
      try {
        const res = await fetch("/api/test-mumu-ipc", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            mumu_path: els.setMumuPath ? els.setMumuPath.value.trim() : "",
            mumu_instance_index: Number((els.setMumuIndex && els.setMumuIndex.value) || 0),
          }),
        }).then((r) => r.json());
        els.diagAdbResult.textContent = `${res.message} (${res.latency_ms ?? 0}ms)`;
        showToast(res.ok ? "MuMu IPC 连通性正常" : "MuMu IPC 连接失败");
      } catch (err) {
        els.diagAdbResult.textContent = `探测异常: ${err.message}`;
      }
    });
  }

  els.btnDiagAdb.addEventListener("click", async () => {
    els.diagAdbResult.textContent = "正在探测 ADB 连接...";
    try {
      const res = await fetch("/api/test-adb", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          adb_host: els.setAdbHost.value.trim(),
          adb_port: Number(els.setAdbPort.value || 5555),
          adb_root_pwd: els.setAdbRoot.value.trim(),
        }),
      }).then((r) => r.json());
      els.diagAdbResult.textContent = `${res.message} (${res.latency_ms}ms)`;
    } catch (err) {
      els.diagAdbResult.textContent = `探测异常: ${err.message}`;
    }
  });

  const saveEngineSettings = async (toastMsg = "本地离线引擎配置已保存") => {
    const payload = {
      engine_mode: els.setEngineMode.value,
      ppo_episodes: Number(els.setPpoEpisodes.value || 400),
      ppo_backend: els.setPpoBackend ? els.setPpoBackend.value : "auto",
      ismcts_sims: Number(els.setIsmctsSims.value || 32),
      ismcts_backend: els.setIsmctsBackend ? els.setIsmctsBackend.value : "auto",
    };
    const res = await apiPost("/api/config", payload);
    if (res && res.ppo_engine) {
      renderPpoEngineStatus(els.setPpoBackendStatus, res.ppo_engine, payload.ppo_backend);
      renderIsmctsEngineStatus(els.setIsmctsBackendStatus, res.ppo_engine, payload.ismcts_backend);
    }
    await refreshState();
    if (toastMsg) showToast(toastMsg);
  };

  els.btnSaveEngine.addEventListener("click", async () => {
    try {
      await saveEngineSettings("本地离线引擎配置已保存");
    } catch (err) {
      showToast(`保存失败: ${err.message}`);
    }
  });

  if (els.setPpoBackend) {
    els.setPpoBackend.addEventListener("change", async () => {
      const val = els.setPpoBackend.value || "auto";
      try {
        await saveEngineSettings(`PPO 训练后端已切换为 ${PPO_BACKEND_LABELS[val] || val}`);
      } catch (err) {
        showToast(`切换 PPO 后端失败: ${err.message}`);
        await refreshState();
      }
    });
  }

  if (els.setIsmctsBackend) {
    els.setIsmctsBackend.addEventListener("change", async () => {
      const val = els.setIsmctsBackend.value || "auto";
      try {
        await saveEngineSettings(`SO-ISMCTS 搜索后端已切换为 ${ISMCTS_BACKEND_LABELS[val] || val}`);
      } catch (err) {
        showToast(`切换 SO-ISMCTS 后端失败: ${err.message}`);
        await refreshState();
      }
    });
  }

  els.btnDiagEngine.addEventListener("click", async () => {
    els.diagEngineResult.textContent = "正在运行本地离线引擎自检...";
    try {
      const res = await fetch("/api/test-engine", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      }).then((r) => r.json());
      els.diagEngineResult.textContent = res.message;
      await refreshState();
    } catch (err) {
      els.diagEngineResult.textContent = `自检失败: ${err.message}`;
    }
  });

  if (els.btnRefreshEnv) {
    els.btnRefreshEnv.addEventListener("click", () => {
      refreshEnvStatus();
    });
  }

  if (els.btnRepairEnv) {
    els.btnRepairEnv.addEventListener("click", async () => {
      els.btnRepairEnv.disabled = true;
      if (els.envRepairResult) {
        els.envRepairResult.textContent = "正在自动检测并配置运行环境（依赖包 + Rust 加速模块 + 目录）…";
      }
      try {
        const res = await apiPost("/api/env/setup", {});
        const actions = Array.isArray(res.actions_taken) && res.actions_taken.length
          ? `已执行: ${res.actions_taken.join(", ")}`
          : "当前运行环境已完整就绪";
        if (els.envRepairResult) {
          els.envRepairResult.textContent = `${actions}（日志: ${res.log_path || "logs/env_setup.log"}）`;
        }
        showToast(res.ok ? "运行环境检测/修复完成" : "运行环境修复存在警告，请查看详情");
        await refreshEnvStatus();
        await refreshDesktopHealth(true);
      } catch (err) {
        if (els.envRepairResult) {
          els.envRepairResult.textContent = `自动配置失败: ${err.message}`;
        }
        showToast(`环境配置失败: ${err.message}`);
      } finally {
        els.btnRepairEnv.disabled = false;
      }
    });
  }

  /* ==================== Layered Hot-Updater Controls ==================== */
  const openHotUpdateModal = async (autoCheck = true) => {
    if (!els.hotUpdateDialog) return;
    if (!els.hotUpdateDialog.open) {
      els.hotUpdateDialog.showModal();
    }
    await refreshUpdateStatus();
    if (autoCheck) {
      await runHotUpdateCheck();
    }
  };

  els.btnOpenUpdateDialog?.addEventListener("click", () => {
    openHotUpdateModal(true);
  });

  els.btnSettingsOpenUpdate?.addEventListener("click", () => {
    openHotUpdateModal(true);
  });

  els.btnSaveUpdateConfig?.addEventListener("click", async () => {
    try {
      const mirror = (els.setUpdateMirror?.value || "").trim();
      const fb = Boolean(els.setUpdateGithubFallback?.checked);
      const res = await apiPost("/api/update/config", {
        mirror_url: mirror,
        enable_github_fallback: fb,
      });
      if (els.settingsUpdateResult) {
        els.settingsUpdateResult.textContent = `已保存更新源: ${res.config?.mirror_url || mirror}`;
      }
      renderUpdateSnapshot(res.status);
      showToast("热更新源配置已保存");
    } catch (err) {
      if (els.settingsUpdateResult) {
        els.settingsUpdateResult.textContent = `保存失败: ${err.message}`;
      }
      showToast(`更新源保存失败: ${err.message}`);
    }
  });

  els.btnUpdateCheck?.addEventListener("click", () => {
    runHotUpdateCheck();
  });

  els.btnUpdateApply?.addEventListener("click", () => {
    runHotUpdateApply();
  });

  els.btnUpdateRollback?.addEventListener("click", () => {
    runHotUpdateRollback();
  });
}

let updatePollTimer = null;
let lastRenderedCheckTs = "";

function formatBytesHuman(bytes) {
  const n = Number(bytes || 0);
  if (!Number.isFinite(n) || n <= 0) return "0 B";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

function setUpdateProgressUi(stateName, pct, message) {
  if (els.updateProgressBar) {
    if (stateName === "checking") {
      els.updateProgressBar.removeAttribute("value");
    } else {
      const clamped = Math.max(0, Math.min(100, Math.round(Number(pct || 0))));
      els.updateProgressBar.value = clamped;
    }
  }
  if (els.updateProgressPct) {
    els.updateProgressPct.textContent =
      stateName === "checking" ? "检测中…" : `${Math.max(0, Math.min(100, Math.round(Number(pct || 0))))}%`;
  }
  if (els.updateStatusText) {
    els.updateStatusText.textContent = message || "";
    els.updateStatusText.classList.toggle("is-ok", stateName === "completed");
    els.updateStatusText.classList.toggle("is-error", stateName === "error");
  }
}

function renderUpdateSnapshot(snapshot) {
  if (!snapshot || typeof snapshot !== "object") return;
  const cfg = snapshot.config || {};
  const local = snapshot.local || {};
  const job = snapshot.job || {};
  const chk = snapshot.last_check || null;

  if (els.setUpdateMirror && document.activeElement !== els.setUpdateMirror && cfg.mirror_url) {
    els.setUpdateMirror.value = cfg.mirror_url;
  }
  if (els.updMirrorInput && document.activeElement !== els.updMirrorInput && cfg.mirror_url) {
    els.updMirrorInput.value = cfg.mirror_url;
  }
  if (els.setUpdateGithubFallback && cfg.enable_github_fallback != null) {
    els.setUpdateGithubFallback.checked = Boolean(cfg.enable_github_fallback);
  }
  if (els.settingsUpdateSummary) {
    els.settingsUpdateSummary.textContent =
      `客户端 v${local.app_version || "0.2.3"} ｜ 数据版本: ${local.data_version || "本地内置"} ｜ ` +
      `逻辑版本: ${local.code_version || local.app_version || "?"} ｜ Rust 加速: ${local.rust_wheel_version || "未安装"}` +
      (local.last_updated_at ? `\n最近热更新: ${local.last_updated_at}` : "");
  }

  if (els.updLocalVer) {
    els.updLocalVer.textContent = `v${local.app_version || "0.2.3"} · ${local.data_version || "本地内置"}`;
  }
  if (els.updLocalMeta) {
    els.updLocalMeta.textContent = `逻辑 ${local.code_version || local.app_version || "?"} · Rust ${local.rust_wheel_version || "无"}`;
  }

  const busy = ["checking", "downloading", "verifying", "applying"].includes(job.state);
  setUpdateProgressUi(job.state || "idle", job.percent || 0, job.message || "就绪");

  if (els.btnUpdateRollback) {
    els.btnUpdateRollback.disabled = busy || !local.backup_available;
    els.btnUpdateRollback.title = local.backup_available
      ? `回滚至 ${local.backup_created_at || "上次更新前"} 备份`
      : "尚未产生热更新备份";
  }
  if (els.btnUpdateCheck) {
    els.btnUpdateCheck.disabled = busy;
  }

  if (chk && chk.ok) {
    const remote = chk.remote || {};
    const layers = chk.layers || {};
    const counts = remote.db_counts || {};
    const hasUpdates = Boolean(chk.has_updates);
    const reqFull = Boolean(chk.requires_full_installer);

    if (els.updateAvailDot) {
      els.updateAvailDot.hidden = !hasUpdates && !reqFull;
    }
    if (els.updRemoteVer) {
      els.updRemoteVer.textContent = `${remote.data_version || "?"} (逻辑 ${remote.code_version || "?"})`;
    }
    if (els.updRemoteMeta) {
      const countTxt = counts.p_idols
        ? `${counts.p_idols} P偶像 · ${counts.cards || 0} 卡牌 · 预计下载 ${formatBytesHuman(chk.total_download_bytes)}`
        : `预计下载 ${formatBytesHuman(chk.total_download_bytes)}`;
      els.updRemoteMeta.textContent = hasUpdates ? countTxt : "全部 4 层均已与远端同步";
    }

    if (els.updFullInstallerBanner) {
      els.updFullInstallerBanner.hidden = !reqFull;
      if (reqFull) {
        const fi = remote.full_installer || {};
        if (els.updFullInstallerText) {
          els.updFullInstallerText.textContent =
            `当前客户端为 v${local.app_version || "?"}，本次更新要求基础程序 >= v${remote.app_min_version || "?"}，请先下载安装 ${fi.filename || "最新安装包"}（安装会自动保留 configs/ 与 logs/）。`;
        }
        if (els.updInstallerMirrorLink && fi.mirror_url) {
          els.updInstallerMirrorLink.href = fi.mirror_url;
        }
        if (els.updInstallerGithubLink && fi.release_url) {
          els.updInstallerGithubLink.href = fi.release_url;
        }
      }
    }

    const isNewCheck = Boolean(chk.checked_at && chk.checked_at !== lastRenderedCheckTs);
    if (isNewCheck) {
      lastRenderedCheckTs = chk.checked_at;
    }

    const dbL = layers.db || {};
    if (els.updChkDb) {
      if (isNewCheck) els.updChkDb.checked = Boolean(dbL.needed);
      els.updChkDb.disabled = busy || !dbL.needed;
    }
    if (els.updLayerDbMeta) {
      els.updLayerDbMeta.textContent = dbL.needed
        ? `需要更新 · 压缩包 ${formatBytesHuman(dbL.download_bytes)}（解压后校验 SQLite 完整性）`
        : "已是最新数据库，无需下载";
    }
    if (els.updLayerDbBadge) {
      els.updLayerDbBadge.textContent = dbL.needed ? formatBytesHuman(dbL.download_bytes) : "最新";
    }

    const asL = layers.assets || {};
    if (els.updChkAssets) {
      if (isNewCheck) els.updChkAssets.checked = Boolean(asL.needed);
      els.updChkAssets.disabled = busy || !asL.needed;
    }
    if (els.updLayerAssetsMeta) {
      els.updLayerAssetsMeta.textContent = asL.needed
        ? `缺失/变更 ${asL.missing_count} 个文件（共索引 ${asL.total_indexed} 项），仅下载增量部分`
        : `本地 ${asL.total_indexed || 0} 项卡面与道具资源均已完整`;
    }
    if (els.updLayerAssetsBadge) {
      els.updLayerAssetsBadge.textContent = asL.needed
        ? `${asL.missing_count} 文件 · ${formatBytesHuman(asL.download_bytes)}`
        : "最新";
    }

    const coL = layers.code || {};
    if (els.updChkCode) {
      if (isNewCheck) els.updChkCode.checked = Boolean(coL.needed);
      els.updChkCode.disabled = busy || !coL.needed;
    }
    if (els.updLayerCodeMeta) {
      els.updLayerCodeMeta.textContent = coL.needed
        ? `包含 ${coL.file_count || 0} 个运行文件（更新后需重启应用生效）`
        : "核心 Python 策略与前端界面已是最新";
    }
    if (els.updLayerCodeBadge) {
      els.updLayerCodeBadge.textContent = coL.needed ? formatBytesHuman(coL.download_bytes) : "最新";
    }

    const whL = layers.rust_wheel || {};
    if (els.updChkWheel) {
      if (isNewCheck) els.updChkWheel.checked = Boolean(whL.needed);
      els.updChkWheel.disabled = busy || !whL.needed;
    }
    if (els.updLayerWheelMeta) {
      els.updLayerWheelMeta.textContent = whL.needed
        ? `发现新版加速轮子 ${whL.filename} (v${whL.version})，下次启动自动安装`
        : "Rust 加速模块无需更新";
    }
    if (els.updLayerWheelBadge) {
      els.updLayerWheelBadge.textContent = whL.needed ? formatBytesHuman(whL.download_bytes) : "最新";
    }

    const notes = Array.isArray(remote.changelog) ? remote.changelog.filter(Boolean) : [];
    if (els.updChangelogWrap && els.updChangelogList) {
      els.updChangelogWrap.hidden = notes.length === 0;
      els.updChangelogList.replaceChildren();
      for (const line of notes) {
        const li = document.createElement("li");
        li.textContent = String(line);
        els.updChangelogList.appendChild(li);
      }
    }

    if (els.btnUpdateApply) {
      els.btnUpdateApply.disabled = busy || !hasUpdates || reqFull;
    }
  } else if (els.btnUpdateApply) {
    els.btnUpdateApply.disabled = true;
  }

  if (busy) {
    if (!updatePollTimer) {
      updatePollTimer = window.setInterval(refreshUpdateStatus, 500);
    }
  } else if (updatePollTimer) {
    window.clearInterval(updatePollTimer);
    updatePollTimer = null;
  }
}

async function refreshUpdateStatus() {
  try {
    const snap = await apiGet("/api/update/status");
    renderUpdateSnapshot(snap);
    return snap;
  } catch (_) {
    return null;
  }
}

async function runHotUpdateCheck() {
  const mirror = (els.updMirrorInput?.value || els.setUpdateMirror?.value || "").trim();
  const verifyAll = Boolean(els.updChkVerifyAll?.checked);
  setUpdateProgressUi("checking", 0, "正在通过 Cloudflare 更新源比对数据库、资源与逻辑版本…");
  if (els.btnUpdateCheck) els.btnUpdateCheck.disabled = true;
  if (els.btnUpdateApply) els.btnUpdateApply.disabled = true;
  try {
    await apiPost("/api/update/check", {
      mirror_url: mirror || undefined,
      verify_all_hashes: verifyAll,
      refresh: true,
    });
    const snap = await refreshUpdateStatus();
    if (snap?.last_check?.has_updates) {
      showToast(`发现增量更新（预计 ${formatBytesHuman(snap.last_check.total_download_bytes)}）`);
    } else {
      showToast("当前数据与代码已是最新版本");
    }
  } catch (err) {
    setUpdateProgressUi("error", 0, `检查更新失败: ${err.message}`);
    showToast(`检查更新失败: ${err.message}`);
  } finally {
    await refreshUpdateStatus();
  }
}

async function runHotUpdateApply() {
  if (els.btnUpdateApply) els.btnUpdateApply.disabled = true;
  if (els.btnUpdateCheck) els.btnUpdateCheck.disabled = true;
  try {
    const res = await apiPost("/api/update/apply", {
      apply_db: Boolean(els.updChkDb?.checked),
      apply_assets: Boolean(els.updChkAssets?.checked),
      apply_code: Boolean(els.updChkCode?.checked),
      apply_wheel: Boolean(els.updChkWheel?.checked),
      blocking: false,
    });
    if (res.status) renderUpdateSnapshot(res.status);
    showToast("已开始后台增量热更新…");
  } catch (err) {
    setUpdateProgressUi("error", 0, `无法启动热更新: ${err.message}`);
    showToast(`热更新启动失败: ${err.message}`);
    await refreshUpdateStatus();
  }
}

async function runHotUpdateRollback() {
  if (els.btnUpdateRollback) els.btnUpdateRollback.disabled = true;
  try {
    const res = await apiPost("/api/update/rollback", {});
    if (res.status) renderUpdateSnapshot(res.status);
    showToast(res.message || "已回滚至上次更新前版本");
    await refreshHifCatalog();
    await refreshHifState();
    state.libraryCache.clear();
  } catch (err) {
    setUpdateProgressUi("error", 0, `回滚失败: ${err.message}`);
    showToast(`回滚失败: ${err.message}`);
    await refreshUpdateStatus();
  }
}

async function refreshEnvStatus() {
  if (!els.envStatusSummary) return;
  try {
    const st = await apiGet("/api/env/status");
    const missing = Array.isArray(st.missing_packages) ? st.missing_packages : [];
    const pkgText = missing.length === 0 ? "全部已就绪" : `缺少: ${missing.join(", ")}`;
    const rustText = st.rust_ppo_available && st.rust_ismcts_available
      ? "Rust PPO + SO-ISMCTS 已加速"
      : "未加载（可自动安装/编译）";
    const wv2Text = st.webview2_installed ? `已安装 (${st.webview2_version || "OK"})` : "未检测到";
    els.envStatusSummary.textContent =
      `Python ${st.python_version || "?"} (${st.python_exe || ""}) ｜ 依赖包: ${pkgText} ｜ 加速引擎: ${rustText} ｜ WebView2: ${wv2Text}\n` +
      `运行日志目录: ${st.logs_dir || "logs/"} ｜ 配置文件目录: ${st.configs_dir || "configs/"}`;
  } catch (err) {
    els.envStatusSummary.textContent = `环境状态获取失败: ${err.message}`;
  }
}

function scheduleHifRefresh() {
  if (state.hifRefreshQueued) return;
  state.hifRefreshQueued = true;
  window.setTimeout(async () => {
    state.hifRefreshQueued = false;
    await refreshHifState();
  }, 80);
}

function startSse() {
  if (!("EventSource" in window)) return;
  const es = new EventSource("/api/events");
  es.addEventListener("state", scheduleRefresh);
  es.addEventListener("hif_state", scheduleHifRefresh);
  es.addEventListener("connected", scheduleRefresh);
  es.addEventListener("update_status", (ev) => {
    try {
      const snap = JSON.parse(ev.data);
      renderUpdateSnapshot(snap);
      if (snap?.job?.state === "completed" && snap?.job?.phase === "done") {
        showToast(snap.job.message || "增量热更新已完成");
      }
    } catch (_) {}
  });
  es.addEventListener("catalog_updated", async () => {
    state.libraryCache.clear();
    await refreshHifCatalog();
    await refreshHifState();
    if (state.activeView === "library") {
      await loadLibrary();
    }
  });
}

function setDesktopPill(el, text, variant, title) {
  if (!el) return;
  el.textContent = text;
  el.className = `desktop-pill desktop-pill--${variant}`;
  if (title) el.title = title;
}

async function refreshDesktopHealth(forceRefresh = false) {
  if (!IS_DESKTOP_MODE) return;
  try {
    const query = forceRefresh ? "?refresh=1" : "";
    const health = await desktopApiGet(`/api/desktop/health${query}`);
    const mumu = health.mumu_instances || {};
    const instList = Array.isArray(mumu.instances) ? mumu.instances : [];
    const runningCount = instList.filter((it) => it && (it.is_android_started || it.is_process_started)).length;

    if (runningCount > 0) {
      setDesktopPill(
        els.desktopPillMumu,
        `MuMu IPC · 已就绪 (${runningCount}/${instList.length})`,
        "ok",
        `已检测到 ${runningCount} 个运行中的 MuMu 实例（共 ${instList.length} 个）`
      );
    } else if (mumu.ok) {
      setDesktopPill(
        els.desktopPillMumu,
        `MuMu IPC · 已定位 (${instList.length} 实例)`,
        "warn",
        `已定位 MuMu IPC DLL (${mumu.mumu_root || ""})，当前无运行中实例`
      );
    } else {
      setDesktopPill(
        els.desktopPillMumu,
        "MuMu IPC · 未检测到",
        "muted",
        mumu.error || "未检测到本机 MuMu IPC 安装目录"
      );
    }

    setDesktopPill(
      els.desktopPillRustPpo,
      health.rust_ppo_available ? "Rust PPO · 已加速" : "Rust PPO · 回退",
      health.rust_ppo_available ? "ok" : "warn",
      health.rust_ppo_available ? "原生 Rust Maskable PPO 引擎已就绪" : "Rust PPO 扩展未加载，将回退至 Python"
    );

    setDesktopPill(
      els.desktopPillRustIsmcts,
      health.rust_ismcts_available ? "Rust SO-ISMCTS · 已加速" : "Rust SO-ISMCTS · 回退",
      health.rust_ismcts_available ? "ok" : "warn",
      health.rust_ismcts_available ? "原生 Rust SO-ISMCTS 树搜索已就绪" : "Rust SO-ISMCTS 未加载，将回退至 Python"
    );
  } catch (err) {
    setDesktopPill(els.desktopPillMumu, "MuMu IPC · 异常", "warn", err.message);
  }
}

function initDesktopToolbar() {
  if (!IS_DESKTOP_MODE || !els.desktopToolbar) return;
  document.body.classList.add("is-desktop-mode");
  els.desktopToolbar.hidden = false;

  els.desktopPillMumu?.addEventListener("click", () => {
    refreshDesktopHealth(true);
  });

  els.btnDesktopImportJson?.addEventListener("click", async () => {
    try {
      const res = await desktopApiPost("/api/desktop/pick-json", {});
      if (res.cancelled || !res.data) return;
      await importHifConfigData(res.data, res.path || "");
      switchView("hif");
    } catch (err) {
      showToast(`导入配置失败: ${err.message}`);
    }
  });

  els.btnDesktopExportJson?.addEventListener("click", async () => {
    try {
      const { data, defaultName } = await exportHifConfigPayload();
      const res = await desktopApiPost("/api/desktop/save-json", {
        data,
        default_name: defaultName,
      });
      if (!res.cancelled) {
        const fname = (res.path || defaultName).split(/[\\/]/).pop();
        await refreshHifCatalog();
        showToast(`已导出配置至 ${fname}`);
      }
    } catch (err) {
      showToast(`导出配置失败: ${err.message}`);
    }
  });

  els.btnDesktopOpenConfigs?.addEventListener("click", async () => {
    try {
      await desktopApiPost("/api/desktop/open-path", { target: "configs" });
      showToast("已打开配置文件目录 (configs/)");
    } catch (err) {
      showToast(`打开配置目录失败: ${err.message}`);
    }
  });

  els.btnDesktopOpenLogs?.addEventListener("click", async () => {
    try {
      await desktopApiPost("/api/desktop/open-path", { target: "logs" });
      showToast("已打开运行日志目录 (logs/)");
    } catch (err) {
      showToast(`打开日志目录失败: ${err.message}`);
    }
  });

  els.btnDesktopOpenDebug?.addEventListener("click", async () => {
    try {
      const res = await desktopApiPost("/api/desktop/open-path", { target: "debug_dir" });
      showToast(res.fallback_to_project_root ? "尚未生成调试截图目录，已打开项目根目录" : "已打开调试截图目录");
    } catch (err) {
      showToast(`打开截图目录失败: ${err.message}`);
    }
  });

  refreshDesktopHealth(false);
  window.setInterval(() => refreshDesktopHealth(false), 15000);
}

/* ==================== Bootstrap ==================== */
setupDialogs();
syncThemeControls();
bindEvents();
refreshState();
initHifWorkbench({
  showToast,
  openCardModal: openCardDetailModal,
  apiGet,
  apiPost,
  desktop: {
    enabled: IS_DESKTOP_MODE,
    apiGet: desktopApiGet,
    apiPost: desktopApiPost,
  },
});
initDesktopToolbar();
startSse();
refreshUpdateStatus();
