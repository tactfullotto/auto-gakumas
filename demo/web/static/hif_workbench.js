/**
 * H.I.F 本戦 3-Profession Configurator, Manual Card/P-Item/Memory Editor,
 * Card/Drink Preference Tuner, and Live Automation Workbench.
 */

const LOADOUT_MODE_DESC = {
  hybrid:
    "混合模式：进入 H.I.F 本戦时自动长按扫描卡组与 P 道具，并自动合并第 3 页手动录入的 H.I.F 回忆效果与开局词条。",
  auto:
    "全自动扫描模式：完全依赖开局识图扫描器识别技能卡、P 道具与部分内置回忆（本页卡组仅供参考预览）。",
  manual:
    "纯手动录入模式：跳过开局扫牌，直接使用下方手填的技能卡组、P 道具及第 3 页回忆注入战斗模拟器与智能体。",
};

const LOADOUT_MODE_SHORT = {
  hybrid: "混合模式 (自动扫卡+手动回忆)",
  auto: "全自动扫描 (Auto Scan)",
  manual: "纯手动录入 (Manual)",
};

const WIKI_GROUP_TITLES = {
  exile_trouble_1: "1. 除外眠気（每场1次 · 使用后随机除外山札/弃牌中1张《眠気》）",
  extra_use_draw_1: "2. 追加使用数+1 & 抽1牌（每场1次 · 使用后+1使用数并抽1张牌）",
  extra_use_2: "3. 追加使用数+1（每场2次 · 使用后+1使用数，最多触发2次）",
};

const hifState = {
  ctx: null,
  catalog: null,
  state: null,
  planCardsCache: new Map(), // plan -> Array<card>
  planDrinksCache: new Map(), // plan -> Array<drink>
  activeTab: "run",
  stage: "roster", // 'roster' | 'workbench'
  lastFrameSeq: -1,
  cardDraftById: new Map(), // local working state before saving when needed
  editingCustCardId: null,
  idolStatsDirty: false,
  memoryTabSynced: false,
  deckMutating: false,
  lastDeckAddClick: { cid: null, ts: 0 },
};

function isUniqueCard(card) {
  if (!card || typeof card !== "object") return false;
  return Boolean(
    card.is_unique ||
    card.is_unique_in_deck ||
    String(card.description || "").includes("重複不可"),
  );
}

function getCardBaseId(card) {
  if (!card || typeof card !== "object") return 0;
  return Number(card.base_id || card.card_id || card.id || 0);
}

const RARITY_RANK = {
  L: 6,
  SSR: 5,
  SR: 4,
  R: 3,
  N: 2,
  T: 1,
};

/** Display labels for p_idols.recommended_effect (raw engine keys → in-game terms). */
const EFFECT_LABELS = {
  goodConditionTurns: "好調",
  perfectConditionTurns: "絶好調",
  concentration: "集中",
  goodImpressionTurns: "好印象",
  motivation: "やる気",
  genki: "元気",
  strength: "強気",
  preservation: "温存",
  fullPower: "全力",
};

const PLAN_LABELS = { sense: "感性", logic: "理性", anomaly: "异常" };

function effectLabel(key, fallback = "") {
  if (!key) return fallback;
  return EFFECT_LABELS[key] || PLAN_LABELS[key] || key;
}

function isUsableForSelectedIdol(card, selectedPid) {
  if ((card.category || "") !== "signature") return true;
  if (!selectedPid) return true;
  const pid = Number(selectedPid);
  return Number(card.p_idol_id) === pid || Number(card.related_p_idol_id) === pid;
}

function sortCardPool(cards, sortMode = "rarity_desc") {
  const copy = [...cards];
  if (sortMode === "id_asc") {
    return copy.sort((a, b) => Number(a.id) - Number(b.id));
  }
  if (sortMode === "id_desc") {
    return copy.sort((a, b) => Number(b.id) - Number(a.id));
  }
  return copy.sort((a, b) => {
    const rDiff = (RARITY_RANK[b.rarity] || 0) - (RARITY_RANK[a.rarity] || 0);
    if (rDiff !== 0) return rDiff;
    const uDiff = Number(Boolean(b.upgraded)) - Number(Boolean(a.upgraded));
    if (uDiff !== 0) return uDiff;
    return Number(a.id) - Number(b.id);
  });
}

function byId(id) {
  return document.getElementById(id);
}

function makeEl(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined && text !== null) el.textContent = String(text);
  return el;
}

async function ensurePlanCards(plan) {
  const key = (plan || "logic").toLowerCase();
  if (hifState.planCardsCache.has(key)) {
    return hifState.planCardsCache.get(key);
  }
  const data = await hifState.ctx.apiGet(`/api/library/cards?plan=${encodeURIComponent(key)}&limit=1000`);
  const items = data.items || [];
  hifState.planCardsCache.set(key, items);
  return items;
}

async function ensurePlanDrinks(plan) {
  const key = (plan || "logic").toLowerCase();
  if (hifState.planDrinksCache.has(key)) {
    return hifState.planDrinksCache.get(key);
  }
  const data = await hifState.ctx.apiGet(`/api/library/drinks?plan=${encodeURIComponent(key)}&limit=100`);
  const items = data.items || [];
  hifState.planDrinksCache.set(key, items);
  return items;
}

function findCardMeta(cardId) {
  const cid = Number(cardId || 0);
  if (!cid) return null;
  for (const list of hifState.planCardsCache.values()) {
    const found = list.find((c) => Number(c.id || c.card_id) === cid);
    if (found) return found;
  }
  const deckCard = (hifState.state?.deck_cards || []).find((c) => Number(c.card_id) === cid);
  return deckCard || null;
}

function setStage(stage) {
  hifState.stage = stage;
  const roster = byId("hif-stage-roster");
  const wb = byId("hif-stage-workbench");
  if (roster) roster.hidden = stage !== "roster";
  if (wb) wb.hidden = stage !== "workbench";
}

function setActiveTab(tabName) {
  hifState.activeTab = tabName;
  for (const btn of document.querySelectorAll(".hif-subtab")) {
    const active = btn.dataset.hifTab === tabName;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  }
  for (const panel of ["run", "loadout", "memory", "prefs"]) {
    const el = byId(`hif-tab-${panel}`);
    if (el) el.hidden = panel !== tabName;
  }
  if (tabName === "loadout") renderLoadoutTab();
  if (tabName === "memory") renderMemoryTab();
  if (tabName === "prefs") renderPrefsTab();
}

/* ==================== Stage 1: Profession & Character Roster ==================== */
function renderRosterStage() {
  const cat = hifState.catalog;
  const st = hifState.state;
  if (!cat || !st) return;

  const activePlan = (st.selected_plan || "logic").toLowerCase();
  const counts = { sense: 0, logic: 0, anomaly: 0 };
  for (const p of cat.p_idols || []) {
    const pl = (p.plan || "").toLowerCase();
    if (pl in counts) counts[pl] += 1;
  }
  for (const pl of ["sense", "logic", "anomaly"]) {
    const cntEl = byId(`hif-count-${pl}`);
    if (cntEl) cntEl.textContent = `${counts[pl]} P偶像`;
  }

  for (const card of document.querySelectorAll(".hif-prof-card")) {
    const isSelected = card.dataset.plan === activePlan;
    card.classList.toggle("is-selected", isSelected);
    card.setAttribute("aria-selected", isSelected ? "true" : "false");
  }

  // Sync existing library dropdowns
  for (const selId of ["hif-import-select", "hif-loadout-import-select"]) {
    const sel = byId(selId);
    if (!sel) continue;
    const prevVal = sel.value;
    sel.replaceChildren();
    const defOpt = makeEl(
      "option",
      "",
      selId === "hif-import-select"
        ? "从 configs/ 配置库选择 JSON 导入..."
        : "从 configs/ 配置库载入..."
    );
    defOpt.value = "";
    sel.appendChild(defOpt);
    for (const fn of cat.existing_libraries || []) {
      const opt = makeEl("option", "", fn);
      opt.value = fn;
      sel.appendChild(opt);
    }
    if (prevVal) sel.value = prevVal;
  }

  const query = (byId("hif-roster-search")?.value || "").trim().toLowerCase();
  const rarityFilter = byId("hif-roster-rarity")?.value || "all";
  const guideOnly = Boolean(byId("hif-roster-guide-only")?.checked);

  const filtered = (cat.p_idols || [])
    .filter((p) => (p.plan || "").toLowerCase() === activePlan)
    .filter((p) => rarityFilter === "all" || (p.rarity || "").toUpperCase() === rarityFilter)
    .filter((p) => !guideOnly || Boolean(p.has_guide))
    .filter((p) => {
      if (!query) return true;
      const hay = `${p.id} ${p.idol_name} ${p.title} ${p.recommended_effect || ""}`.toLowerCase();
      return hay.includes(query);
    })
    .sort((a, b) => {
      if (Boolean(a.has_guide) !== Boolean(b.has_guide)) return a.has_guide ? -1 : 1;
      const rarOrder = { SSR: 0, SR: 1, R: 2 };
      const ra = rarOrder[(a.rarity || "").toUpperCase()] ?? 9;
      const rb = rarOrder[(b.rarity || "").toUpperCase()] ?? 9;
      if (ra !== rb) return ra - rb;
      return Number(b.id) - Number(a.id);
    });

  const grid = byId("hif-roster-grid");
  if (!grid) return;
  grid.replaceChildren();

  if (filtered.length === 0) {
    grid.appendChild(makeEl("div", "glass-card hif-empty-hint", "当前筛选条件下没有匹配的 P 偶像。"));
    return;
  }

  for (const idol of filtered) {
    const card = makeEl("button", "glass-card hif-idol-card");
    card.type = "button";
    if (Number(st.selected_p_idol_id) === Number(idol.id)) {
      card.classList.add("is-active-idol");
    }

    const media = makeEl("div", "hif-idol-media");
    if (idol.icon_url) {
      const img = document.createElement("img");
      img.src = idol.icon_url;
      img.alt = `${idol.title} ${idol.idol_name}`;
      img.loading = "lazy";
      img.width = 64;
      img.height = 64;
      media.appendChild(img);
    } else {
      media.appendChild(makeEl("span", "hif-avatar-fallback", (idol.idol_name || "P").slice(0, 1)));
    }

    const body = makeEl("div", "hif-idol-body");
    const topRow = makeEl("div", "hif-idol-top");
    topRow.appendChild(makeEl("span", `badge-mini hif-rar-${(idol.rarity || "SSR").toLowerCase()}`, idol.rarity || "SSR"));
    topRow.appendChild(makeEl("span", "muted-note", `#${idol.id}`));
    if (idol.has_guide) {
      topRow.appendChild(makeEl("span", "hif-guide-tag", "★ 已适配"));
    }

    const nameEl = makeEl("h3", "hif-idol-name", `[${idol.title}] ${idol.idol_name}`);
    const effEl = makeEl("p", "hif-idol-eff", `推荐轴：${effectLabel(idol.recommended_effect, effectLabel(activePlan))}`);

    body.append(topRow, nameEl, effEl);
    if (idol.unique_p_item?.name) {
      body.appendChild(makeEl("p", "hif-idol-item", `固有道具：${idol.unique_p_item.name}`));
    }

    const cta = makeEl("span", "hif-idol-cta", "选择并配置 →");
    card.append(media, body, cta);

    card.addEventListener("click", async () => {
      try {
        await hifState.ctx.apiPost("/api/hif/select-idol", {
          plan: activePlan,
          p_idol_id: idol.id,
          auto_seed_signature: true,
        });
        await refreshHifState({ forceStatsSync: true, forceSlotsRender: true });
        setStage("workbench");
        setActiveTab("run");
        hifState.ctx.showToast(`已选择 [${idol.title}] ${idol.idol_name}`);
      } catch (err) {
        hifState.ctx.showToast(`选择角色失败: ${err.message}`);
      }
    });
    grid.appendChild(card);
  }
}

/* ==================== Stage 2: Workbench Header & Tab 1 (Run) ==================== */
function renderWorkbenchHeader() {
  const st = hifState.state;
  if (!st) return;

  const plan = (st.selected_plan || "logic").toLowerCase();
  const idol = st.p_idol;

  const avImg = byId("hif-wb-avatar");
  const avFallback = byId("hif-wb-avatar-fallback");
  if (idol?.icon_url) {
    avImg.src = idol.icon_url;
    avImg.hidden = false;
    avFallback.hidden = true;
  } else {
    avImg.hidden = true;
    avFallback.hidden = false;
    avFallback.textContent = idol?.idol_name ? idol.idol_name.slice(0, 1) : plan.slice(0, 1).toUpperCase();
  }

  byId("hif-wb-idol-name").textContent = idol
    ? `[${idol.title}] ${idol.idol_name} (#${idol.id})`
    : `未指定角色 · ${plan.toUpperCase()} 通用配置`;

  const planPill = byId("hif-wb-plan-pill");
  planPill.textContent = plan.toUpperCase();
  planPill.className = `hif-prof-pill hif-prof-pill--${plan}`;

  const effPill = byId("hif-wb-eff-pill");
  effPill.textContent = idol?.recommended_effect
    ? effectLabel(idol.recommended_effect)
    : st.run_config?.scenario_id || "hif_honsen";

  const statusPill = byId("hif-wb-status-pill");
  statusPill.textContent = st.running ? "RUNNING" : "IDLE";
  statusPill.classList.toggle("is-running", Boolean(st.running));

  byId("hif-wb-idol-sub").textContent = idol?.unique_p_item?.name
    ? `固有道具：${idol.unique_p_item.name} · 当前录入 ${st.deck_ids?.length || 0} 张卡 / ${Object.keys(st.card_memory_hooks || {}).length} 条回忆`
    : `当前录入 ${st.deck_ids?.length || 0} 张技能卡 / ${st.p_items?.length || 0} 个 P 道具 / ${Object.keys(st.card_memory_hooks || {}).length} 条回忆`;

  for (const lblId of ["hif-launch-label", "hif-launch-main-label"]) {
    const el = byId(lblId);
    if (el) el.textContent = st.running ? "⏹ 停止 H.I.F 任务" : "▶ 启动 H.I.F 自动化";
  }
  for (const btnId of ["btn-hif-launch", "btn-hif-launch-main"]) {
    const btn = byId(btnId);
    if (btn) btn.classList.toggle("is-running", Boolean(st.running));
  }
}

const CONTROLLER_MODE_LABEL = {
  mumu_ipc: "MuMu 原生 IPC",
  adb: "ADB 模拟触控",
};

const CONTROLLER_MODE_BADGE = {
  mumu_ipc: "MUMU IPC",
  adb: "ADB",
};

export const PPO_BACKEND_LABELS = {
  auto: "自动 (Rust 优先 / 自动回退)",
  rust: "Rust 多线程 (强制)",
  python: "Python (NumPy 纯CPU)",
};

export const ISMCTS_BACKEND_LABELS = {
  auto: "自动 (Rust 优先 / 自动回退)",
  rust: "Rust 搜索 (强制)",
  python: "Python 纯CPU",
};

const TRAIN_BACKEND_SHORT = {
  rust: "Rust",
  python: "Python",
  disk_cache: "磁盘缓存",
};

const ISMCTS_BACKEND_SHORT = {
  rust: "Rust",
  python: "Python",
};

export function renderPpoEngineStatus(el, engineStatus, fallbackConfigured = "auto") {
  if (!el) return;
  if (!engineStatus || typeof engineStatus !== "object") {
    el.textContent = "检测中…";
    el.className = "ppo-status-pill ppo-status-pill--muted";
    el.title = "正在获取 PPO 训练引擎状态";
    delete el.dataset.rustAvailable;
    delete el.dataset.configuredBackend;
    return;
  }

  const configured = String(engineStatus.configured_backend || fallbackConfigured || "auto");
  const rustAvailable = Boolean(engineStatus.rust_available);
  const rustImportError = engineStatus.rust_import_error ? String(engineStatus.rust_import_error) : "";
  const lastBackend = engineStatus.last_train_backend ? String(engineStatus.last_train_backend) : null;
  const lastElapsed = engineStatus.last_train_elapsed_s;
  const lastEpisodes = engineStatus.last_train_episodes;
  const lastBestVal = engineStatus.last_train_best_val;
  const fallbackReasons = Array.isArray(engineStatus.last_fallback_reasons)
    ? engineStatus.last_fallback_reasons.filter(Boolean).map(String)
    : [];
  const pretrainStatus = engineStatus.pretrain_status ?? null;

  const formatElapsed = (sec) => {
    if (typeof sec !== "number" || !Number.isFinite(sec)) return "";
    return ` ${sec.toFixed(sec >= 10 ? 1 : 2)}s`;
  };

  let text = rustAvailable ? "Rust 就绪" : "Rust 未安装";
  const fellBack = lastBackend === "python" && fallbackReasons.length > 0;
  let pretrainFailed = false;

  if (lastBackend) {
    const bLabel = TRAIN_BACKEND_SHORT[lastBackend] || lastBackend;
    const elapsedStr = formatElapsed(lastElapsed);
    text += ` · 上次 ${bLabel}${elapsedStr}${fellBack ? " (回退)" : ""}`;
  } else if (pretrainStatus) {
    if (typeof pretrainStatus === "string") {
      if (pretrainStatus === "running") {
        text += " · 预训练中";
      } else if (pretrainStatus === "failed" || pretrainStatus === "error") {
        text += " · 预训练异常";
        pretrainFailed = true;
      }
    } else if (typeof pretrainStatus === "object") {
      const psState = String(pretrainStatus.status || pretrainStatus.state || "");
      if (pretrainStatus.error || pretrainStatus.ok === false || psState === "failed" || psState === "error") {
        text += " · 预训练异常";
        pretrainFailed = true;
      } else if (pretrainStatus.running || psState === "running") {
        text += " · 预训练中";
      } else if (pretrainStatus.backend) {
        const pbLabel = TRAIN_BACKEND_SHORT[pretrainStatus.backend] || String(pretrainStatus.backend);
        text += ` · 预训练 ${pbLabel}${formatElapsed(pretrainStatus.elapsed_s)}`;
      }
    }
  }

  let variant = "ppo-status-pill--ok";
  if (configured === "rust" && !rustAvailable) {
    variant = "ppo-status-pill--danger";
  } else if (!rustAvailable || fellBack || pretrainFailed) {
    variant = "ppo-status-pill--warn";
  }

  const tooltipLines = [
    `已选引擎: ${PPO_BACKEND_LABELS[configured] || configured}`,
    `Rust 扩展 (gakumas_sim_rs): ${rustAvailable ? "已安装就绪" : "未安装 / 不可用"}`,
  ];
  if (!rustAvailable && rustImportError) {
    tooltipLines.push(`不可用原因: ${rustImportError}`);
  }
  if (lastBackend) {
    const bLabel = TRAIN_BACKEND_SHORT[lastBackend] || lastBackend;
    tooltipLines.push(`上次训练后端: ${bLabel}${formatElapsed(lastElapsed)}`);
    if (typeof lastEpisodes === "number" && Number.isFinite(lastEpisodes)) {
      tooltipLines.push(`上次训练轮数: ${lastEpisodes}`);
    }
    if (typeof lastBestVal === "number" && Number.isFinite(lastBestVal)) {
      tooltipLines.push(`上次最佳评估分: ${Math.round(lastBestVal).toLocaleString()}`);
    }
  }
  if (fallbackReasons.length > 0) {
    tooltipLines.push(`回退 Python 原因: ${fallbackReasons.join("; ")}`);
  }
  if (pretrainStatus) {
    if (typeof pretrainStatus === "string") {
      tooltipLines.push(`异步预训练状态: ${pretrainStatus}`);
    } else if (typeof pretrainStatus === "object") {
      const parts = [];
      if (pretrainStatus.status || pretrainStatus.state) {
        parts.push(String(pretrainStatus.status || pretrainStatus.state));
      }
      if (pretrainStatus.backend) {
        parts.push(`backend=${pretrainStatus.backend}`);
      }
      if (typeof pretrainStatus.elapsed_s === "number" && Number.isFinite(pretrainStatus.elapsed_s)) {
        parts.push(`${pretrainStatus.elapsed_s.toFixed(2)}s`);
      }
      if (pretrainStatus.error) {
        parts.push(`错误: ${pretrainStatus.error}`);
      }
      if (parts.length > 0) {
        tooltipLines.push(`异步预训练: ${parts.join(" · ")}`);
      }
    }
  }

  el.textContent = text;
  el.className = `ppo-status-pill ${variant}`;
  el.title = tooltipLines.join("\n");
  el.dataset.rustAvailable = String(rustAvailable);
  el.dataset.configuredBackend = configured;
}

export function renderIsmctsEngineStatus(el, engineStatus, fallbackConfigured = "auto") {
  if (!el) return;
  if (!engineStatus || typeof engineStatus !== "object") {
    el.textContent = "检测中…";
    el.className = "ppo-status-pill ppo-status-pill--muted";
    el.title = "正在获取 SO-ISMCTS 搜索后端状态";
    delete el.dataset.rustIsmctsAvailable;
    delete el.dataset.configuredBackend;
    return;
  }

  const configured = String(engineStatus.ismcts_configured_backend || fallbackConfigured || "auto");
  const rustAvailable = Boolean(engineStatus.rust_ismcts_available);
  const rustImportError = engineStatus.rust_import_error ? String(engineStatus.rust_import_error) : "";
  const lastBackend = engineStatus.last_ismcts_backend ? String(engineStatus.last_ismcts_backend) : null;
  const lastElapsedMs = engineStatus.last_ismcts_elapsed_ms;
  const fallbackReasons = Array.isArray(engineStatus.last_ismcts_fallback_reasons)
    ? engineStatus.last_ismcts_fallback_reasons.filter(Boolean).map(String)
    : [];

  const formatElapsedMs = (ms) => {
    if (typeof ms !== "number" || !Number.isFinite(ms)) return "";
    return ` ${ms >= 100 ? Math.round(ms) : ms.toFixed(1)}ms`;
  };

  let text = rustAvailable ? "Rust 就绪" : "Rust 未安装";
  const fellBack = lastBackend === "python" && fallbackReasons.length > 0;

  if (lastBackend) {
    const bLabel = ISMCTS_BACKEND_SHORT[lastBackend] || lastBackend;
    const elapsedStr = formatElapsedMs(lastElapsedMs);
    text += ` · 上次搜索: ${bLabel}${elapsedStr}${fellBack ? " (回退)" : ""}`;
  }

  let variant = "ppo-status-pill--ok";
  if (configured === "rust" && !rustAvailable) {
    variant = "ppo-status-pill--danger";
  } else if (!rustAvailable || fellBack) {
    variant = "ppo-status-pill--warn";
  }

  const tooltipLines = [
    `已选搜索后端: ${ISMCTS_BACKEND_LABELS[configured] || configured}`,
    `Rust SO-ISMCTS (RustISMCTSSearcher): ${rustAvailable ? "已安装就绪" : "未安装 / 不可用"}`,
  ];
  if (!rustAvailable && rustImportError) {
    tooltipLines.push(`不可用原因: ${rustImportError}`);
  }
  if (lastBackend) {
    const bLabel = ISMCTS_BACKEND_SHORT[lastBackend] || lastBackend;
    tooltipLines.push(`上次搜索后端: ${bLabel}${formatElapsedMs(lastElapsedMs)}`);
  }
  if (fallbackReasons.length > 0) {
    tooltipLines.push(`回退 Python 原因: ${fallbackReasons.join("; ")}`);
  }

  el.textContent = text;
  el.className = `ppo-status-pill ${variant}`;
  el.title = tooltipLines.join("\n");
  el.dataset.rustIsmctsAvailable = String(rustAvailable);
  el.dataset.configuredBackend = configured;
}

function syncControllerModePanels(mode) {
  const cm = mode === "adb" ? "adb" : "mumu_ipc";
  const mumuBox = byId("hif-mumu-ipc-fields");
  const adbBox = byId("hif-adb-fields");
  if (mumuBox) mumuBox.hidden = cm !== "mumu_ipc";
  if (adbBox) adbBox.hidden = cm !== "adb";
  const chip = byId("hif-input-mode-chip");
  if (chip) {
    chip.textContent = CONTROLLER_MODE_BADGE[cm] || cm.toUpperCase();
    chip.classList.toggle("panel-badge--accent", cm === "mumu_ipc");
  }
}

function renderRunTab() {
  const st = hifState.state;
  if (!st) return;
  const rc = st.run_config || {};
  const ctrlMode = rc.controller_mode === "adb" ? "adb" : "mumu_ipc";

  for (const r of document.querySelectorAll('input[name="hif-controller-mode"]')) {
    r.checked = r.value === ctrlMode;
  }
  syncControllerModePanels(ctrlMode);

  for (const r of document.querySelectorAll('input[name="hif-loadout-mode"]')) {
    r.checked = r.value === st.loadout_mode;
  }
  const modeChip = byId("hif-mode-chip");
  if (modeChip) modeChip.textContent = (st.loadout_mode || "hybrid").toUpperCase();

  const setVal = (id, val) => {
    const el = byId(id);
    if (el && document.activeElement !== el) el.value = val ?? "";
  };
  setVal("hif-mumu-index", rc.mumu_instance_index ?? 0);
  setVal("hif-mumu-display-id", rc.mumu_display_id ?? 0);
  setVal("hif-mumu-path", rc.mumu_path || "");
  const chkHumanize = byId("hif-humanize-input");
  if (chkHumanize) chkHumanize.checked = Boolean(rc.humanize_input ?? true);
  setVal("hif-adb-host", rc.adb_host || "127.0.0.1");
  setVal("hif-adb-port", rc.adb_port || 16384);
  setVal("hif-scenario-id", rc.scenario_id || "hif_honsen");
  setVal("hif-max-steps", rc.max_steps || 450);
  setVal("hif-delay", rc.delay ?? 0.5);
  setVal("hif-ppo-episodes", rc.ppo_episodes || 2000);
  setVal("hif-ppo-backend", rc.ppo_backend || "auto");
  setVal("hif-ismcts-sims", rc.ismcts_sims || 64);
  setVal("hif-ismcts-backend", rc.ismcts_backend || "auto");
  renderPpoEngineStatus(byId("hif-ppo-backend-status"), st.ppo_engine, rc.ppo_backend || "auto");
  renderIsmctsEngineStatus(byId("hif-ismcts-backend-status"), st.ppo_engine, rc.ismcts_backend || "auto");
  setVal("hif-library-out", rc.library_out || "");
  setVal("hif-csv-out", rc.csv_out || "");
  setVal("hif-debug-dir", rc.debug_dir || "");
  const chkHome = byId("hif-stop-home");
  if (chkHome) chkHome.checked = Boolean(rc.stop_on_home_return ?? true);
  const chkAsyncPretrain = byId("hif-async-pretrain");
  if (chkAsyncPretrain) chkAsyncPretrain.checked = Boolean(rc.async_pretrain_after_shop ?? true);

  const kpi = st.runtime_kpi || {};
  byId("hif-step-badge").textContent = `STEP ${st.step_count || 0}`;
  byId("hif-kpi-scene").textContent = kpi.scene_type || "idle";
  byId("hif-kpi-turn").textContent = kpi.week ? `W${kpi.week} · T${kpi.turn}/余${kpi.turns_remaining}` : "—";
  byId("hif-kpi-hp").textContent = kpi.max_stamina ? `${kpi.stamina}/${kpi.max_stamina} (${kpi.genki || 0})` : "—";
  byId("hif-kpi-score").textContent = Number(kpi.score || 0).toLocaleString();
  byId("hif-kpi-ppts").textContent = `${kpi.p_points || 0} P`;
  byId("hif-kpi-summary").textContent = `${st.deck_ids?.length || 0}卡 / ${Object.keys(st.card_memory_hooks || {}).length}回忆 / 禁${st.preferences?.banned_drink_ids?.length || 0}饮`;

  if (st.frame_seq !== hifState.lastFrameSeq) {
    hifState.lastFrameSeq = st.frame_seq;
    const img = byId("hif-live-img");
    if (img) img.src = `/api/hif/frame?seq=${st.frame_seq}`;
  }
  const fSrc = byId("hif-frame-source");
  if (fSrc) fSrc.textContent = `${st.frame_source || "idle"} · ${st.frame_meta?.width || 540}×${st.frame_meta?.height || 960}`;

  const logBox = byId("hif-logs-container");
  if (logBox) {
    logBox.replaceChildren();
    for (const entry of st.logs || []) {
      const row = makeEl("div", "log-line");
      row.appendChild(makeEl("span", "log-time", entry.time || ""));
      row.appendChild(makeEl("span", `log-tag log-tag--${entry.level || "info"}`, `[${(entry.level || "info").toUpperCase()}]`));
      row.appendChild(makeEl("span", "log-msg", entry.message || ""));
      logBox.appendChild(row);
    }
    logBox.scrollTop = logBox.scrollHeight;
  }
}

const PLAN_LABEL_ZH = {
  free: "全职业",
  sense: "感性",
  logic: "理性",
  anomaly: "非凡",
};

function createPItemIconEl(item, size = 20) {
  const srcType = String(item?.source_type || "support");
  const fallbackSpan = () => {
    const iconEl = makeEl(
      "span",
      `icon-start hif-pitem-fallback-icon hif-pitem-fallback-icon--${srcType}`,
    );
    iconEl.style.setProperty("--icon-style-size", `${size}px`);
    iconEl.setAttribute("aria-hidden", "true");
    return iconEl;
  };
  const iconUrl = item?.icon_url;
  if (!iconUrl) {
    return fallbackSpan();
  }
  const img = document.createElement("img");
  img.src = iconUrl;
  img.alt = "";
  img.width = size;
  img.height = size;
  img.loading = "lazy";
  img.decoding = "async";
  img.className = size <= 24 ? "hif-pitem-chip-icon" : "hif-pitem-icon";
  img.addEventListener(
    "error",
    () => {
      img.replaceWith(fallbackSpan());
    },
    { once: true },
  );
  return img;
}

function renderPItemPresets() {
  const st = hifState.state;
  const cat = hifState.catalog;
  const presetBox = byId("hif-pitem-presets");
  if (!st || !cat || !presetBox) return;

  presetBox.replaceChildren();
  const activePid = st.selected_p_idol_id ? Number(st.selected_p_idol_id) : null;
  const activePlan = (st.selected_plan || "logic").toLowerCase();
  const q = (byId("hif-pitem-filter-q")?.value || "").trim().toLowerCase();
  const srcFilter = byId("hif-pitem-filter-source")?.value || "all";

  const scopedPresets = (cat.p_items || []).filter((preset) => {
    if (preset.source_type === "pIdol") {
      if (!activePid || Number(preset.p_idol_id) !== activePid) return false;
    } else {
      const pPlan = String(preset.plan || "free").toLowerCase();
      if (pPlan && pPlan !== "free" && pPlan !== activePlan) return false;
    }
    if (srcFilter === "pIdol" && preset.source_type !== "pIdol") return false;
    if (srcFilter === "stage" && preset.mode !== "stage") return false;
    if (srcFilter === "support" && preset.source_type !== "support") return false;
    if (srcFilter === "produce" && preset.source_type !== "produce") return false;
    if (q) {
      const hay = `${preset.item_id || ""} ${preset.name || ""} ${preset.description || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const bucketRank = (preset) => {
    if (preset.source_type === "pIdol") {
      return preset.upgraded ? 1 : 0;
    }
    const pPlan = String(preset.plan || "free").toLowerCase();
    const isPlanSpecific = pPlan === activePlan;
    if (preset.mode === "stage") return isPlanSpecific ? 2 : 3;
    return isPlanSpecific ? 4 : 5;
  };

  const sortedPresets = [...scopedPresets].sort((a, b) => {
    const diff = bucketRank(a) - bucketRank(b);
    if (diff !== 0) return diff;
    return Number(a.item_id || 0) - Number(b.item_id || 0);
  });

  if (sortedPresets.length === 0) {
    presetBox.appendChild(makeEl("span", "muted-note", "当前筛选条件下无可用 P 道具"));
    return;
  }

  for (const preset of sortedPresets) {
    const chip = makeEl("button", "hif-preset-chip");
    chip.type = "button";
    const planLabel = PLAN_LABEL_ZH[String(preset.plan || "free").toLowerCase()] || preset.plan || "全职业";
    chip.title = `${preset.name} [${planLabel} · ${preset.mode === "stage" ? "战中" : "培育期"} · ${preset.source_type || "support"}]${preset.description ? `\n${preset.description}` : ""}`;
    if (activePid && preset.source_type === "pIdol" && Number(preset.p_idol_id) === activePid) {
      chip.classList.add("is-highlighted");
    }
    chip.appendChild(createPItemIconEl(preset, 20));
    chip.appendChild(makeEl("span", "hif-preset-chip-label", preset.name));
    chip.addEventListener("click", async () => {
      const curItems = [...(hifState.state?.p_items || [])];
      if (
        curItems.some(
          (it) =>
            Number(it.item_id) === Number(preset.item_id) ||
            (it.canonical_name === preset.canonical_name && (!it.plan || !preset.plan || it.plan === preset.plan)),
        )
      ) {
        hifState.ctx.showToast(`已存在道具：${preset.name}`);
        return;
      }
      const pairIdx = preset.upgrade_pair_id != null
        ? curItems.findIndex((it) => Number(it.item_id) === Number(preset.upgrade_pair_id))
        : -1;
      if (pairIdx >= 0) {
        curItems[pairIdx] = { ...preset };
      } else {
        curItems.push({ ...preset });
      }
      await saveLoadout({ p_items: curItems });
    });
    presetBox.appendChild(chip);
  }
}

const STAT_SHORT_LABEL = { vocal: "Vo", dance: "Da", visual: "Vi" };

function readIdolStatsFromDom(fallbackStats = null) {
  const fb = fallbackStats || hifState.state?.idol_stats || { vocal: 2400, dance: 1400, visual: 1800 };
  const parseField = (elId, key, dflt) => {
    const raw = byId(elId)?.value;
    if (raw !== undefined && raw !== null && String(raw).trim() !== "") {
      const n = Number(raw);
      if (Number.isFinite(n)) return Math.max(0, Math.min(5000, Math.round(n)));
    }
    return Number(fb[key] ?? dflt);
  };
  return {
    vocal: parseField("hif-stat-vo", "vocal", 2400),
    dance: parseField("hif-stat-da", "dance", 1400),
    visual: parseField("hif-stat-vi", "visual", 1800),
  };
}

function deriveStatOrderFromStats(stats, defaultOrder) {
  const dflt =
    Array.isArray(defaultOrder) && defaultOrder.length === 3
      ? defaultOrder
      : ["vocal", "visual", "dance"];
  const vals = {
    vocal: Math.max(0, Number(stats?.vocal || 0)),
    dance: Math.max(0, Number(stats?.dance || 0)),
    visual: Math.max(0, Number(stats?.visual || 0)),
  };
  const uniqueVals = new Set(Object.values(vals));
  if (Math.max(...Object.values(vals)) <= 0 || uniqueVals.size <= 1) {
    return [...dflt];
  }
  const tieRank = Object.fromEntries(dflt.map((k, idx) => [k, 3 - idx]));
  return ["vocal", "dance", "visual"].sort(
    (a, b) => (vals[b] - vals[a]) || ((tieRank[b] || 0) - (tieRank[a] || 0)),
  );
}

function renderStatOrderBadge(statsOverride = null) {
  const badge = byId("hif-stat-order-badge");
  if (!badge) return;
  const st = hifState.state || {};
  const dfltOrder = Array.isArray(st.default_stat_order) && st.default_stat_order.length === 3
    ? st.default_stat_order
    : ["vocal", "visual", "dance"];
  const stats = statsOverride || readIdolStatsFromDom(st.idol_stats);
  const effOrder = deriveStatOrderFromStats(stats, dfltOrder);
  const isCustom = effOrder.join(",") !== dfltOrder.join(",");
  const fmt = (ord) => ord.map((k) => STAT_SHORT_LABEL[k] || k).join(" > ");
  if (isCustom) {
    badge.textContent = `主属性优先级：${fmt(effOrder)}（已手动覆盖默认 ${fmt(dfltOrder)}）`;
    badge.classList.add("is-custom");
  } else {
    badge.textContent = `主属性优先级：${fmt(effOrder)}（角色默认，调大对应数值可切换主练属性）`;
    badge.classList.remove("is-custom");
  }
}

function syncIdolStatsDom(st, { force = false } = {}) {
  if (!st) return;
  if (force) {
    hifState.idolStatsDirty = false;
  }
  const stats = st.idol_stats || {};
  for (const [id, k] of [["hif-stat-vo", "vocal"], ["hif-stat-da", "dance"], ["hif-stat-vi", "visual"]]) {
    const el = byId(id);
    if (!el) continue;
    if (force || (!hifState.idolStatsDirty && document.activeElement !== el)) {
      el.value = stats[k] ?? 0;
    }
  }
  renderStatOrderBadge(hifState.idolStatsDirty ? null : stats);
}

/* ==================== Tab 2: Cards & P-Items Manual/Auto Editor ==================== */
async function renderLoadoutTab() {
  const st = hifState.state;
  const cat = hifState.catalog;
  if (!st || !cat) return;

  const lm = st.loadout_mode || "hybrid";
  byId("hif-loadout-mode-label").textContent = LOADOUT_MODE_SHORT[lm] || lm;
  byId("hif-loadout-mode-desc").textContent = LOADOUT_MODE_DESC[lm] || "";

  syncIdolStatsDom(st);

  // Deck list
  const deckList = byId("hif-deck-list");
  const deckCards = st.deck_cards || [];
  byId("hif-deck-count").textContent = String(deckCards.length);
  deckList.replaceChildren();

  if (deckCards.length === 0) {
    deckList.appendChild(makeEl("div", "hif-empty-note", "暂无录入技能卡。可点击右上角「载入角色固有卡」，或在右侧卡池点击加入，或切换到全自动扫描。"));
  } else {
    deckCards.forEach((card, idx) => {
      const row = makeEl("div", "hif-deck-row");

      const left = makeEl("div", "hif-deck-left");
      if (card.icon_url) {
        const img = document.createElement("img");
        img.src = card.icon_url;
        img.alt = card.name;
        img.width = 40;
        img.height = 40;
        img.className = "hif-mini-icon";
        img.addEventListener("click", () => hifState.ctx.openCardModal({ ...card, id: card.card_id, type: card.card_type }));
        left.appendChild(img);
      }

      const info = makeEl("div", "hif-deck-info");
      const title = makeEl("strong", "", `${idx + 1}. ${card.name} (#${card.card_id})`);
      const cardIsUnique = isUniqueCard(card);
      const meta = makeEl(
        "span",
        "muted-note",
        `${(card.card_type || "").toUpperCase()} · ${card.rarity}${card.limit_count === 1 ? " · 限1" : ""}${cardIsUnique ? " · 重複不可" : ""}`,
      );
      info.append(title, meta);

      const hookTags = formatHookPills(card.memory_hooks);
      const custTags = formatCustomizationPills(card.customizations);
      if (hookTags.length > 0 || custTags.length > 0) {
        const tagWrap = makeEl("div", "hif-inline-tags");
        custTags.forEach((t) => tagWrap.appendChild(makeEl("span", "badge-mini hif-cust-pill", t)));
        hookTags.forEach((t) => tagWrap.appendChild(makeEl("span", "badge-mini hif-hook-pill", t)));
        info.appendChild(tagWrap);
      }
      left.appendChild(info);

      const actions = makeEl("div", "hif-deck-actions");
      if (cardIsUnique) {
        const btnUnique = makeEl("button", "btn-secondary btn-compact", "重複不可");
        btnUnique.type = "button";
        btnUnique.disabled = true;
        btnUnique.title = "此技能卡为重複不可，卡组中最多录入 1 张";
        actions.appendChild(btnUnique);
      } else {
        const btnDup = makeEl("button", "btn-secondary btn-compact", "+1");
        btnDup.type = "button";
        btnDup.addEventListener("click", () => addCardToDeck(card));
        actions.appendChild(btnDup);
      }

      const btnCust = makeEl("button", "btn-secondary btn-compact", "✨强化");
      btnCust.type = "button";
      btnCust.title = "配置开局入手、限次解除、数值增加等卡牌強化 (カスタマイズ)";
      btnCust.addEventListener("click", () => openCardCustomizationModal(card));

      const btnMem = makeEl("button", "btn-secondary btn-compact", "回忆");
      btnMem.type = "button";
      btnMem.addEventListener("click", () => {
        setActiveTab("memory");
        const sel = byId("hif-hook-card-select");
        if (sel) {
          sel.value = String(card.card_id);
          loadHookFormForCard(card.card_id);
        }
      });

      const btnDel = makeEl("button", "btn-secondary btn-compact hif-btn-danger", "移除");
      btnDel.type = "button";
      btnDel.addEventListener("click", () =>
        mutateDeck((ids) => ids.filter((_, i) => i !== idx))
      );

      actions.append(btnCust, btnMem, btnDel);
      row.append(left, actions);
      deckList.appendChild(row);
    });
  }

  // P-Item presets (strictly scoped to active P-idol + active profession/free) & equipped list
  renderPItemPresets();

  const pItemList = byId("hif-pitem-list");
  const pItems = st.p_items || [];
  byId("hif-pitem-count").textContent = String(pItems.length);
  pItemList.replaceChildren();
  const catPItems = cat.p_items || [];
  for (let i = 0; i < pItems.length; i++) {
    const it = pItems[i];
    const row = makeEl("div", "hif-pitem-row");
    const catMatch = catPItems.find((p) => Number(p.item_id) === Number(it.item_id) || p.canonical_name === (it.canonical_name || it.name));
    const iconUrl = it.icon_url || catMatch?.icon_url || null;
    const planCode = String(it.plan || catMatch?.plan || "").toLowerCase();
    const planLabel = planCode ? (PLAN_LABEL_ZH[planCode] || planCode) : "";
    const metaParts = [it.rarity || "SSR", ...(planLabel ? [planLabel] : []), it.mode === "stage" ? "战中" : "培育期", it.source_type || "support"];

    const left = makeEl("div", "hif-pitem-left");
    left.appendChild(createPItemIconEl({ ...it, icon_url: iconUrl }, 32));
    const info = makeEl("div", "hif-pitem-info");
    info.appendChild(makeEl("strong", "", `${it.canonical_name || it.name} (${metaParts.join(" · ")})`));
    if (it.description) {
      info.appendChild(makeEl("span", "muted-note", it.description));
    }
    left.appendChild(info);

    const actionsWrap = makeEl("div", "hif-item-actions");
    const pairId = it.upgrade_pair_id ?? catMatch?.upgrade_pair_id;
    const pairDef = pairId != null ? catPItems.find((p) => Number(p.item_id) === Number(pairId)) : null;
    if (pairDef) {
      const isUp = Boolean(it.upgraded ?? catMatch?.upgraded ?? String(it.canonical_name || it.name || "").endsWith("+"));
      const toggleBtn = makeEl("button", "btn-secondary btn-compact", isUp ? "切换未强化" : "切换强化+");
      toggleBtn.type = "button";
      toggleBtn.addEventListener("click", async () => {
        const next = pItems.map((item, idx) => (idx === i ? { ...pairDef } : item));
        await saveLoadout({ p_items: next });
      });
      actionsWrap.appendChild(toggleBtn);
    }
    const rmBtn = makeEl("button", "btn-secondary btn-compact hif-btn-danger", "删除");
    rmBtn.type = "button";
    rmBtn.addEventListener("click", async () => {
      const next = pItems.filter((_, idx) => idx !== i);
      await saveLoadout({ p_items: next });
    });
    actionsWrap.appendChild(rmBtn);
    row.append(left, actionsWrap);
    pItemList.appendChild(row);
  }

  // Card Pool Picker
  await renderCardPicker();
}

async function renderCardPicker() {
  const st = hifState.state;
  if (!st) return;
  const plan = (st.selected_plan || "logic").toLowerCase();
  const cards = await ensurePlanCards(plan);

  const q = (byId("hif-card-picker-q")?.value || "").trim().toLowerCase();
  const typeF = byId("hif-card-picker-type")?.value || "all";
  const catF = byId("hif-card-picker-cat")?.value || "usable";
  const rarityF = byId("hif-card-picker-rarity")?.value || "all";
  const upF = byId("hif-card-picker-up")?.value || "all";
  const sortF = byId("hif-card-picker-sort")?.value || "rarity_desc";

  const filtered = cards.filter((c) => {
    if (typeF !== "all" && (c.type || "").toLowerCase() !== typeF) return false;
    if (catF === "usable") {
      if (!isUsableForSelectedIdol(c, st.selected_p_idol_id)) return false;
    } else if (catF !== "all" && (c.category || "") !== catF) {
      return false;
    }
    if (rarityF !== "all" && (c.rarity || "").toUpperCase() !== rarityF.toUpperCase()) return false;
    if (upF === "upgraded" && !c.upgraded) return false;
    if (upF === "base" && c.upgraded) return false;
    if (q) {
      const hay = `${c.id} ${c.name} ${c.description || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const sorted = sortCardPool(filtered, sortF);
  byId("hif-card-picker-count").textContent = `匹配 ${sorted.length} 张（全量展示）`;
  const grid = byId("hif-card-picker-grid");
  grid.replaceChildren();

  const deckCardsCur = st.deck_cards || [];
  const uniqueByBase = new Map();
  const countByCardId = new Map();
  deckCardsCur.forEach((dc, idx) => {
    const dcid = Number(dc.card_id || dc.id || 0);
    countByCardId.set(dcid, (countByCardId.get(dcid) || 0) + 1);
    if (isUniqueCard(dc)) {
      const dbid = getCardBaseId(dc);
      if (dbid && !uniqueByBase.has(dbid)) {
        uniqueByBase.set(dbid, { idx, card_id: dcid, name: dc.name, upgraded: Boolean(dc.upgraded) });
      }
    }
  });

  for (const c of sorted) {
    const item = makeEl("div", "hif-picker-card");
    const head = makeEl("div", "hif-picker-head");
    if (c.icon_url) {
      const img = document.createElement("img");
      img.src = c.icon_url;
      img.alt = c.name;
      img.width = 40;
      img.height = 40;
      img.loading = "lazy";
      img.addEventListener("click", () => hifState.ctx.openCardModal(c));
      head.appendChild(img);
    }
    const metaCol = makeEl("div", "hif-picker-meta");
    metaCol.appendChild(makeEl("strong", "", `${c.name} (#${c.id})`));
    const custCount = (c.available_customization_ids || []).length;
    const custHint = custCount > 0 ? ` · 可強化×${custCount}` : "";
    const cIsUnique = isUniqueCard(c);
    metaCol.appendChild(
      makeEl(
        "span",
        "muted-note",
        `${(c.type || "").toUpperCase()} · ${c.rarity}${c.limit_count === 1 ? " · 限1" : ""}${cIsUnique ? " · 重複不可" : ""}${custHint}`,
      ),
    );
    head.appendChild(metaCol);

    const existingUnique = cIsUnique ? uniqueByBase.get(getCardBaseId(c)) : null;
    const curCount = countByCardId.get(Number(c.id)) || 0;
    let addBtn;
    if (existingUnique && Number(existingUnique.card_id) === Number(c.id)) {
      addBtn = makeEl("button", "btn-secondary btn-compact", "✓ 已录入");
      addBtn.type = "button";
      addBtn.disabled = true;
      addBtn.title = "重複不可卡牌已在卡组中，不可重复加入";
    } else if (existingUnique) {
      addBtn = makeEl(
        "button",
        "btn-secondary btn-compact",
        c.upgraded ? "⇄ 替换强化+" : "⇄ 替换未强化",
      );
      addBtn.type = "button";
      addBtn.title = `当前卡组已有同系列重複不可卡 ${existingUnique.name}，点击将原地替换`;
      addBtn.addEventListener("click", () => addCardToDeck(c));
    } else {
      addBtn = makeEl(
        "button",
        "btn-secondary btn-compact",
        curCount > 0 ? `＋加入 (已×${curCount})` : "＋加入",
      );
      addBtn.type = "button";
      addBtn.addEventListener("click", () => addCardToDeck(c));
    }

    const desc = makeEl("p", "hif-picker-desc", c.description || "");
    item.append(head, desc, addBtn);
    grid.appendChild(item);
  }
}

function formatCustomizationPills(custEntry) {
  if (!custEntry || typeof custEntry !== "object") return [];
  const pills = [];
  const custCatalog = hifState.catalog?.customizations || {};
  const lvls = custEntry.levels || {};
  for (const [cid, lvRaw] of Object.entries(lvls)) {
    const lv = Number(lvRaw || 0);
    if (lv <= 0) continue;
    const def = custCatalog[String(cid)];
    const nm = def?.name || `強化#${cid}`;
    pills.push(def && def.max_level > 1 ? `✨${nm} Lv${lv}` : `✨${nm}`);
  }
  const mods = custEntry.modifiers || {};
  if (mods.force_initial_hand) pills.push("✨開始時手札");
  if (mods.remove_limit) pills.push("✨制限削除");
  if (Number(mods.cost_reduction || 0) !== 0) pills.push(`✨コスト-${mods.cost_reduction}`);
  const modLabels = [
    ["score_delta", "パラメータ"],
    ["good_impression_delta", "好印象"],
    ["motivation_delta", "やる気"],
    ["genki_delta", "元気"],
    ["good_condition_delta", "好調"],
    ["concentration_delta", "集中"],
    ["full_power_charge_delta", "全力値"],
  ];
  for (const [mk, lbl] of modLabels) {
    const v = Number(mods[mk] || 0);
    if (v !== 0) pills.push(`✨${lbl}${v > 0 ? `+${v}` : v}`);
  }
  return pills;
}

function openCardCustomizationModal(card) {
  const dialog = byId("hif-card-cust-dialog");
  if (!dialog || !card) return;
  const cid = Number(card.card_id || card.id);
  hifState.editingCustCardId = cid;

  const fullMeta = findCardMeta(cid) || card;
  byId("hif-cust-dialog-title").textContent = `技能卡强化 · ${card.name} (#${cid})`;
  byId("hif-cust-card-meta").textContent = `${(card.card_type || card.type || "").toUpperCase()} · ${card.rarity || ""} ｜ 原始效果：${card.description || fullMeta.description || "—"}`;

  const saved = (hifState.state?.card_customizations || {})[String(cid)] || card.customizations || {};
  const savedLevels = saved.levels || {};
  const savedMods = saved.modifiers || {};

  const availIds = card.available_customization_ids || fullMeta.available_customization_ids || [];
  const custCatalog = hifState.catalog?.customizations || {};
  const officialWrap = byId("hif-cust-official-wrap");
  officialWrap.replaceChildren();

  if (availIds.length === 0) {
    officialWrap.appendChild(
      makeEl(
        "div",
        "muted-note",
        "该卡无官方固定自定义词条（如固有卡或未强化基础卡），可直接使用下方「2. 通用额外强化与数值微调」配置开局入手或数值增加。",
      ),
    );
  } else {
    for (const rawCustId of availIds) {
      const custIdStr = String(rawCustId);
      const def = custCatalog[custIdStr] || { id: rawCustId, name: `強化 #${custIdStr}`, max_level: 1, summary: "" };
      const row = makeEl("div", "hif-cust-official-row");

      const info = makeEl("div", "hif-cust-official-info");
      const priceTxt = Array.isArray(def.prices) && def.prices.length > 0 ? ` (${def.prices.join("/")}P)` : "";
      info.appendChild(makeEl("strong", "", `${def.name}${priceTxt} [#${custIdStr}]`));
      if (def.summary) {
        info.appendChild(makeEl("span", "muted-note", def.summary));
      }

      const sel = document.createElement("select");
      sel.className = "hif-cust-level-select";
      sel.dataset.custId = custIdStr;
      const offOpt = makeEl("option", "", "未启用");
      offOpt.value = "0";
      sel.appendChild(offOpt);
      const maxLv = Math.max(1, Number(def.max_level || 1));
      for (let lv = 1; lv <= maxLv; lv++) {
        const opt = makeEl("option", "", maxLv > 1 ? `启用 Lv${lv}` : "启用");
        opt.value = String(lv);
        sel.appendChild(opt);
      }
      sel.value = String(Number(savedLevels[custIdStr] || 0));

      row.append(info, sel);
      officialWrap.appendChild(row);
    }
  }

  byId("hif-cust-mod-fih").checked = Boolean(savedMods.force_initial_hand);
  byId("hif-cust-mod-nolimit").checked = Boolean(savedMods.remove_limit);
  byId("hif-cust-mod-cost").value = String(Number(savedMods.cost_reduction || 0));
  byId("hif-cust-mod-score").value = String(Number(savedMods.score_delta || 0));
  byId("hif-cust-mod-gi").value = String(Number(savedMods.good_impression_delta || 0));
  byId("hif-cust-mod-mot").value = String(Number(savedMods.motivation_delta || 0));
  byId("hif-cust-mod-genki").value = String(Number(savedMods.genki_delta || 0));
  byId("hif-cust-mod-gc").value = String(Number(savedMods.good_condition_delta || 0));
  byId("hif-cust-mod-conc").value = String(Number(savedMods.concentration_delta || 0));
  byId("hif-cust-mod-fp").value = String(Number(savedMods.full_power_charge_delta || 0));

  dialog.showModal();
}

async function addCardToDeck(card) {
  const cid = Number(card?.card_id || card?.id || 0);
  if (!cid) return;
  const now = Date.now();
  if (hifState.deckMutating) return;
  if (hifState.lastDeckAddClick.cid === cid && now - hifState.lastDeckAddClick.ts < 350) {
    return;
  }
  hifState.lastDeckAddClick = { cid, ts: now };

  const deckCards = hifState.state?.deck_cards || [];
  if (isUniqueCard(card)) {
    const baseId = getCardBaseId(card);
    const existingIdx = deckCards.findIndex(
      (dc) => isUniqueCard(dc) && getCardBaseId(dc) === baseId,
    );
    if (existingIdx >= 0) {
      const existing = deckCards[existingIdx];
      if (Number(existing.card_id || existing.id) === cid) {
        hifState.ctx?.showToast?.(`「${card.name}」为重複不可卡，卡组中最多录入 1 张`);
        return;
      }
      await mutateDeck((ids) => ids.map((id, i) => (i === existingIdx ? cid : id)));
      hifState.ctx?.showToast?.(`已将同系列重複不可卡 ${existing.name} 替换为 ${card.name}`);
      return;
    }
  }
  await mutateDeck((ids) => [...ids, cid]);
}

async function mutateDeck(transformFn) {
  if (hifState.deckMutating) return;
  hifState.deckMutating = true;
  try {
    const curIds = [...(hifState.state?.deck_ids || [])];
    const nextIds = transformFn(curIds);
    await saveLoadout({ deck_ids: nextIds });
  } finally {
    hifState.deckMutating = false;
  }
}

async function saveLoadout(extra = {}) {
  const payload = { ...extra };
  if (!extra.seed_signature && !("idol_stats" in extra)) {
    payload.idol_stats = hifState.idolStatsDirty
      ? readIdolStatsFromDom()
      : { ...(hifState.state?.idol_stats || readIdolStatsFromDom()) };
  }
  await hifState.ctx.apiPost("/api/hif/loadout", payload);
  hifState.idolStatsDirty = false;
  await refreshHifState({ forceStatsSync: true });
}

/* ==================== Tab 3: Manual H.I.F Memory Editor ==================== */
function formatHookPills(hooks) {
  if (!hooks || typeof hooks !== "object") return [];
  const tags = [];
  if (hooks.force_initial_hand) tags.push("开局必上手");
  if (hooks.exiles_trouble_on_play) tags.push("除外1眠気");
  if (hooks.free_extra_use_first_play || Number(hooks.extra_use_limit || 0) > 0) {
    const lim = Number(hooks.extra_use_limit || 1);
    const drawS = Number(hooks.draw_on_play || 0) > 0 ? `+抽${hooks.draw_on_play}牌` : "";
    tags.push(`+1使用数${drawS}(限${lim}次)`);
  }
  return tags;
}

function buildHookCardOption(cardId, name, rarity, iconUrl) {
  const opt = document.createElement("option");
  opt.value = String(cardId);
  if (iconUrl) {
    opt.dataset.iconUrl = iconUrl;
    const img = document.createElement("img");
    img.src = iconUrl;
    img.alt = "";
    img.width = 24;
    img.height = 24;
    img.loading = "lazy";
    img.decoding = "async";
    img.className = "hif-hook-opt-icon";
    opt.appendChild(img);
  }
  opt.appendChild(makeEl("span", "hif-hook-opt-label", `${name} (#${cardId} · ${rarity})`));
  return opt;
}

function syncHookCardPreviewIcon(cardId) {
  const sel = byId("hif-hook-card-select");
  const previewImg = byId("hif-hook-card-preview-icon");
  if (!previewImg) return;
  const targetVal = cardId != null ? String(cardId) : String(sel?.value || "");
  const matchedOpt =
    sel && [...(sel.options || [])].find((o) => o.value === targetVal)
    || sel?.selectedOptions?.[0]
    || null;
  const iconUrl = matchedOpt?.dataset?.iconUrl || findCardMeta(targetVal)?.icon_url || "";
  if (iconUrl) {
    previewImg.src = iconUrl;
    previewImg.hidden = false;
  } else {
    previewImg.removeAttribute("src");
    previewImg.hidden = true;
  }
}

function loadHookFormForCard(cardId) {
  syncHookCardPreviewIcon(cardId);
  const hooks = (hifState.state?.card_memory_hooks || {})[String(cardId)] || {};
  byId("hif-hook-force-init").checked = Boolean(hooks.force_initial_hand);
  byId("hif-hook-exile").checked = Boolean(hooks.exiles_trouble_on_play);
  const extraOn = Boolean(hooks.free_extra_use_first_play || Number(hooks.extra_use_limit || 0) > 0);
  byId("hif-hook-extra-use").checked = extraOn;
  byId("hif-hook-extra-limit").value = String(Number(hooks.extra_use_limit || 1) >= 2 ? 2 : 1);
  byId("hif-hook-draw").checked = Number(hooks.draw_on_play || 0) > 0;
}

async function renderMemoryTab(options = {}) {
  const st = hifState.state;
  const cat = hifState.catalog;
  if (!st || !cat) return;

  const plan = (st.selected_plan || "logic").toLowerCase();
  const planCards = await ensurePlanCards(plan);
  const memCat = cat.memory_catalog || {};

  if (memCat.rule_note) {
    byId("hif-memory-rule-note").textContent = memCat.rule_note;
  }
  byId("hif-wiki-plan-tag").textContent = plan.toUpperCase();

  // Populate card select (Deck cards first, then rest of plan pool) with leading card icons
  const sel = byId("hif-hook-card-select");
  const prevSel = sel.value;
  sel.replaceChildren();
  const selBtn = document.createElement("button");
  selBtn.type = "button";
  selBtn.appendChild(document.createElement("selectedcontent"));
  sel.appendChild(selBtn);

  const seenInSelect = new Set();
  const deckGroup = document.createElement("optgroup");
  deckGroup.label = "当前卡组中的技能卡";
  for (const dc of st.deck_cards || []) {
    if (seenInSelect.has(dc.card_id)) continue;
    seenInSelect.add(dc.card_id);
    deckGroup.appendChild(buildHookCardOption(dc.card_id, dc.name, dc.rarity, dc.icon_url));
  }
  if (deckGroup.childElementCount > 0) sel.appendChild(deckGroup);

  const poolGroup = document.createElement("optgroup");
  poolGroup.label = `${plan.toUpperCase()} 全职业可配置技能卡`;
  for (const pc of planCards) {
    if (seenInSelect.has(pc.id) || (pc.type || "") === "trouble") continue;
    seenInSelect.add(pc.id);
    poolGroup.appendChild(buildHookCardOption(pc.id, pc.name, pc.rarity, pc.icon_url));
  }
  sel.appendChild(poolGroup);
  if (prevSel && [...sel.options].some((o) => o.value === prevSel)) {
    sel.value = prevSel;
    syncHookCardPreviewIcon(sel.value);
  } else if (sel.options.length > 0) {
    loadHookFormForCard(sel.value);
  } else {
    syncHookCardPreviewIcon("");
  }

  // Render active hooks
  const hooksList = byId("hif-active-hooks-list");
  const hooksEntries = Object.entries(st.hooks_enriched || {});
  byId("hif-hook-count").textContent = String(hooksEntries.length);
  hooksList.replaceChildren();

  if (hooksEntries.length === 0) {
    hooksList.appendChild(makeEl("div", "hif-empty-note", "暂未配置指定技能的回忆追加效果。可从上方表单或右侧攻略站速查表点击一键绑定。"));
  } else {
    for (const [cid, item] of hooksEntries) {
      const row = makeEl("div", "hif-hook-row");
      const left = makeEl("div", "hif-deck-left");
      if (item.icon_url) {
        const img = document.createElement("img");
        img.src = item.icon_url;
        img.alt = item.name;
        img.width = 36;
        img.height = 36;
        img.className = "hif-mini-icon";
        left.appendChild(img);
      }
      const info = makeEl("div", "hif-deck-info");
      info.appendChild(makeEl("strong", "", `${item.name} (#${cid})`));
      const tagsWrap = makeEl("div", "hif-inline-tags");
      for (const pill of formatHookPills(item.hooks)) {
        tagsWrap.appendChild(makeEl("span", "badge-mini hif-hook-pill", pill));
      }
      info.appendChild(tagsWrap);
      left.appendChild(info);

      const rm = makeEl("button", "btn-secondary btn-compact hif-btn-danger", "删除");
      rm.type = "button";
      rm.addEventListener("click", async () => {
        const nextHooks = { ...(hifState.state?.card_memory_hooks || {}) };
        delete nextHooks[cid];
        await hifState.ctx.apiPost("/api/hif/memories", { card_memory_hooks: nextHooks });
        await refreshHifState();
      });
      row.append(left, rm);
      hooksList.appendChild(row);
    }
  }

  // Render Wiki Quick-Reference Presets for active plan
  const wikiBox = byId("hif-wiki-presets-container");
  wikiBox.replaceChildren();
  const planGroups = (memCat.plans || {})[plan] || {};
  for (const [gKey, entries] of Object.entries(planGroups)) {
    const sec = makeEl("div", "hif-wiki-group");
    const baseTitle = WIKI_GROUP_TITLES[gKey] || gKey;
    sec.appendChild(makeEl("h3", "hif-wiki-group-title", `${baseTitle}（${entries.length}张）`));
    const chipWrap = makeEl("div", "hif-chip-pool");
    for (const entry of entries) {
      const chip = makeEl("button", "hif-preset-chip", `+ ${entry.upgraded_name || entry.name}`);
      chip.type = "button";
      const rarityBadge = entry.rarity ? `[${entry.rarity}] ` : "";
      chip.title = `${rarityBadge}${entry.template_label_ja}\n点击一键绑定到 #${entry.upgraded_card_id || entry.card_id}`;
      const targetCid = String(entry.upgraded_card_id || entry.card_id);
      if ((st.card_memory_hooks || {})[targetCid] || (st.card_memory_hooks || {})[String(entry.card_id)]) {
        chip.classList.add("is-highlighted");
      }
      chip.addEventListener("click", async () => {
        const curHooks = { ...(hifState.state?.card_memory_hooks || {}) };
        const existing = { ...(curHooks[targetCid] || {}) };
        const preserved = existing.force_initial_hand ? { force_initial_hand: true } : {};
        curHooks[targetCid] = { ...preserved, ...(entry.hooks || {}) };
        await hifState.ctx.apiPost("/api/hif/memories", { card_memory_hooks: curHooks });
        await refreshHifState();
        hifState.ctx.showToast(`已绑定 H.I.F 回忆：${entry.upgraded_name || entry.name} -> ${entry.template_label_zh}`);
      });
      chipWrap.appendChild(chip);
    }
    sec.appendChild(chipWrap);
    wikiBox.appendChild(sec);
  }
  const unimplList = (memCat.unimplemented_sr || {})[plan] || [];
  if (unimplList.length > 0) {
    const names = unimplList.map((u) => u.name).filter(Boolean).join(" / ");
    if (names) {
      wikiBox.appendChild(
        makeEl("p", "muted-note hif-wiki-unimpl-note", `未实装 H.I.F 专属アビリティ的 SR 卡（勿在ゼミ浪费重抽）：${names}`),
      );
    }
  }

  renderMemorySummary(st);

  // Render 4 Memory Slots
  const slotsGrid = byId("hif-memory-slots-grid");
  const activeEl = document.activeElement;
  const editingSlotField = Boolean(
    activeEl
      && activeEl.closest?.("#hif-memory-slots-grid")
      && ["INPUT", "SELECT", "TEXTAREA"].includes(activeEl.tagName)
  );
  const hasDirtySlotDraft = Boolean(
    slotsGrid?.querySelector?.('.hif-slot-add-bar[data-dirty="1"]')
  );
  const planChanged = slotsGrid.dataset.renderedPlan !== plan;
  if (!options?.forceSlotsRender && !planChanged && (editingSlotField || hasDirtySlotDraft)) {
    return;
  }

  slotsGrid.dataset.renderedPlan = plan;
  slotsGrid.replaceChildren();
  const allPassiveTemplates = memCat.passive_templates || [];
  const passiveTemplates = allPassiveTemplates.filter(
    (pt) => !pt.plans || pt.plans.includes("all") || pt.plans.includes(plan)
  );
  const slots = st.memory_slots || [];

  for (let sIdx = 0; sIdx < 4; sIdx++) {
    const slotData = slots[sIdx] || { slot: sIdx + 1, label: `メモリー #${sIdx + 1}`, owner_name: "", passives: [] };
    const card = makeEl("div", "glass-card hif-slot-card");
    card.dataset.slotIndex = String(sIdx);

    const head = makeEl("div", "hif-slot-head");
    head.appendChild(makeEl("strong", "", `编成回忆 #${sIdx + 1}`));
    const ownerInput = document.createElement("input");
    ownerInput.type = "text";
    ownerInput.className = "hif-slot-owner";
    ownerInput.placeholder = "备注标题（例：美鈴 S+ 回忆）";
    ownerInput.value = slotData.owner_name || "";
    head.appendChild(ownerInput);
    card.appendChild(head);

    const passiveList = makeEl("div", "hif-slot-passives");
    const curPassives = slotData.passives || [];
    for (let pIdx = 0; pIdx < curPassives.length; pIdx++) {
      const mp = curPassives[pIdx];
      const pRow = makeEl("div", "hif-passive-row");
      const tmpl = allPassiveTemplates.find((pt) => pt.key === mp.key);
      const isForeignPlan = Boolean(
        tmpl?.plans && !tmpl.plans.includes("all") && !tmpl.plans.includes(plan)
      );
      const baseLbl = tmpl?.label || mp.label || mp.key;
      pRow.appendChild(makeEl("span", "", isForeignPlan ? `${baseLbl} (非当前职业)` : baseLbl));
      if (mp.key === "custom_note") {
        pRow.appendChild(makeEl("strong", "", mp.note || ""));
      } else {
        const valEdit = document.createElement("input");
        valEdit.type = "number";
        valEdit.min = "0";
        valEdit.max = "999";
        valEdit.className = "hif-passive-val";
        valEdit.dataset.passiveIndex = String(pIdx);
        valEdit.value = String(mp.value ?? 0);
        valEdit.addEventListener("input", () => {
          valEdit.dataset.dirty = "1";
        });
        valEdit.addEventListener("change", () => {
          valEdit.dataset.dirty = "1";
        });
        pRow.appendChild(valEdit);
      }
      const delP = makeEl("button", "btn-secondary btn-compact", "✕");
      delP.type = "button";
      delP.addEventListener("click", async () => {
        const { nextSlots } = collectMemorySlotsFromDom({ commitDirtyDrafts: false });
        nextSlots[sIdx].passives = (nextSlots[sIdx].passives || []).filter((_, i) => i !== pIdx);
        await hifState.ctx.apiPost("/api/hif/memories", { memory_slots: nextSlots });
        await refreshHifState({ forceSlotsRender: true });
      });
      pRow.appendChild(delP);
      passiveList.appendChild(pRow);
    }
    card.appendChild(passiveList);

    const addBar = makeEl("div", "hif-slot-add-bar");
    const tmplSel = document.createElement("select");
    tmplSel.className = "hif-slot-draft-key";
    for (const pt of passiveTemplates) {
      const opt = makeEl("option", "", pt.label);
      opt.value = pt.key;
      tmplSel.appendChild(opt);
    }
    const valInput = document.createElement("input");
    valInput.type = "number";
    valInput.className = "hif-slot-draft-val";
    valInput.min = "0";
    valInput.max = "999";
    valInput.value = String(passiveTemplates[0]?.default_value ?? 2);
    const noteInput = document.createElement("input");
    noteInput.type = "text";
    noteInput.className = "hif-slot-draft-note";
    noteInput.placeholder = "备注内容";
    noteInput.hidden = true;

    const markDraftDirty = () => {
      addBar.dataset.dirty = "1";
    };
    tmplSel.addEventListener("change", () => {
      const chosen = passiveTemplates.find((pt) => pt.key === tmplSel.value);
      const isCustom = tmplSel.value === "custom_note";
      valInput.hidden = isCustom;
      noteInput.hidden = !isCustom;
      if (chosen && !isCustom) valInput.value = String(chosen.default_value ?? 1);
      markDraftDirty();
    });
    valInput.addEventListener("input", markDraftDirty);
    valInput.addEventListener("change", markDraftDirty);
    noteInput.addEventListener("input", markDraftDirty);
    noteInput.addEventListener("change", markDraftDirty);

    const addBtn = makeEl("button", "btn-secondary btn-compact", "+词条");
    addBtn.type = "button";
    const submitAdd = async () => {
      const chosen = passiveTemplates.find((pt) => pt.key === tmplSel.value);
      const { nextSlots } = collectMemorySlotsFromDom({ commitDirtyDrafts: false });
      nextSlots[sIdx].owner_name = ownerInput.value;
      nextSlots[sIdx].passives.push({
        key: tmplSel.value,
        label: chosen?.label || tmplSel.value,
        value: tmplSel.value === "custom_note" ? 0 : Number(valInput.value || 0),
        note: noteInput.value.trim(),
      });
      await hifState.ctx.apiPost("/api/hif/memories", { memory_slots: nextSlots });
      await refreshHifState({ forceSlotsRender: true });
    };
    addBtn.addEventListener("click", submitAdd);
    valInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        submitAdd();
      }
    });
    noteInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        submitAdd();
      }
    });

    addBar.append(tmplSel, valInput, noteInput, addBtn);
    card.appendChild(addBar);
    slotsGrid.appendChild(card);
  }
}

function renderMemorySummary(st) {
  const sumEl = byId("hif-memory-passives-summary");
  if (!sumEl) return;
  const passives = st?.memory_passives || [];
  if (!passives.length) {
    sumEl.textContent = "尚未配置开局通用词条。可直接在下方槽位选择词条并填写数值，点击「+词条」或直接点击「保存 4 槽位设置」提交。";
    return;
  }
  const curPlan = String(st?.plan || "").toLowerCase();
  const allTemplates = hifState.catalog?.memory_catalog?.passive_templates || [];
  const agg = new Map();
  for (const mp of passives) {
    if (!mp || !mp.key) continue;
    if (mp.key === "custom_note") continue;
    const val = Number(mp.value || 0);
    if (val <= 0) continue;
    const tmpl = allTemplates.find((pt) => pt.key === mp.key);
    if (curPlan && tmpl?.plans && !tmpl.plans.includes("all") && !tmpl.plans.includes(curPlan)) {
      continue;
    }
    const lbl = tmpl?.label || mp.label || mp.key;
    agg.set(lbl, (agg.get(lbl) || 0) + val);
  }
  const parts = Array.from(agg.entries()).map(([lbl, total]) => `${lbl.replace("+X", `+${total}`)}`);
  sumEl.textContent = `当前已生效开局词条（共 ${passives.length} 条）：${parts.join(" ｜ ") || `${passives.length} 条备注`}`;
}

function collectMemorySlotsFromDom({ commitDirtyDrafts = true } = {}) {
  const nextSlots = structuredClone(hifState.state?.memory_slots || []);
  while (nextSlots.length < 4) {
    nextSlots.push({
      slot: nextSlots.length + 1,
      label: `メモリー #${nextSlots.length + 1}`,
      owner_name: "",
      passives: [],
    });
  }
  let hasUnsavedChanges = false;
  const memCat = hifState.catalog?.memory_catalog || {};
  const passiveTemplates = memCat.passive_templates || [];

  document.querySelectorAll("#hif-memory-slots-grid .hif-slot-card").forEach((cardEl) => {
    const idx = Number(cardEl.dataset.slotIndex);
    if (!Number.isInteger(idx) || idx < 0 || idx >= nextSlots.length) return;
    const slotObj = nextSlots[idx];
    if (!Array.isArray(slotObj.passives)) slotObj.passives = [];

    const ownerInp = cardEl.querySelector(".hif-slot-owner");
    if (ownerInp && ownerInp.value !== (slotObj.owner_name || "")) {
      slotObj.owner_name = ownerInp.value;
      hasUnsavedChanges = true;
    }

    cardEl.querySelectorAll(".hif-passive-val").forEach((valEl) => {
      const pIdx = Number(valEl.dataset.passiveIndex);
      if (Number.isInteger(pIdx) && slotObj.passives[pIdx]) {
        const nextVal = Math.max(0, Number(valEl.value || 0));
        if (nextVal !== Number(slotObj.passives[pIdx].value || 0) || valEl.dataset.dirty === "1") {
          slotObj.passives[pIdx].value = nextVal;
          hasUnsavedChanges = true;
        }
      }
    });

    if (commitDirtyDrafts) {
      const addBar = cardEl.querySelector(".hif-slot-add-bar");
      if (addBar && addBar.dataset.dirty === "1") {
        const key = addBar.querySelector(".hif-slot-draft-key")?.value || "";
        const val = Math.max(0, Number(addBar.querySelector(".hif-slot-draft-val")?.value || 0));
        const note = (addBar.querySelector(".hif-slot-draft-note")?.value || "").trim();
        const chosen = passiveTemplates.find((pt) => pt.key === key);
        if (key && ((key === "custom_note" && note.length > 0) || (key !== "custom_note" && val > 0))) {
          slotObj.passives.push({
            key,
            label: chosen?.label || key,
            value: key === "custom_note" ? 0 : val,
            note,
          });
          hasUnsavedChanges = true;
        }
      }
    }
  });

  return { nextSlots, hasUnsavedChanges };
}

/* ==================== Tab 4: Produce Card & Drink Preferences ==================== */
let _prefSaveQueue = Promise.resolve();
let _lastPrefFilteredCards = [];

function getFilteredPrefCards(planCards, st) {
  const prefs = st?.preferences || {};
  const priSet = new Set((prefs.priority_card_ids || []).map(Number));
  const keepSet = new Set((prefs.keep_card_ids || []).map(Number));
  const avoidSet = new Set((prefs.avoid_card_ids || []).map(Number));

  const q = (byId("hif-pref-card-q")?.value || "").trim().toLowerCase();
  const typeF = byId("hif-pref-card-type")?.value || "all";
  const catF = byId("hif-pref-card-cat")?.value || "usable";
  const rarityF = byId("hif-pref-card-rarity")?.value || "all";
  const upF = byId("hif-pref-card-up")?.value || "all";
  const effF = byId("hif-pref-card-effect")?.value || "all";
  const statusF = byId("hif-pref-card-status")?.value || "all";
  const sortF = byId("hif-pref-card-sort")?.value || "rarity_desc";

  const rawMatches = (planCards || [])
    .filter((c) => (c.type || "") !== "trouble")
    .filter((c) => {
      if (typeF !== "all" && (c.type || "").toLowerCase() !== typeF) return false;
      if (catF === "usable") {
        if (!q && !isUsableForSelectedIdol(c, st.selected_p_idol_id)) return false;
        if (q && !isUsableForSelectedIdol(c, st.selected_p_idol_id)) return false;
      } else if (catF !== "all" && (c.category || "") !== catF) {
        return false;
      }
      if (rarityF !== "all" && (c.rarity || "").toUpperCase() !== rarityF.toUpperCase()) return false;
      if (upF === "upgraded" && !c.upgraded) return false;
      if (upF === "base" && c.upgraded) return false;
      if (effF !== "all") {
        const effHay = `${c.name || ""} ${c.description || ""} ${c.dsl_actions || ""} ${c.dsl_effects || ""}`;
        if (!effHay.includes(effF)) return false;
      }
      const cidNum = Number(c.id);
      if (statusF === "unassigned" && (priSet.has(cidNum) || keepSet.has(cidNum) || avoidSet.has(cidNum))) return false;
      if (statusF === "priority" && !priSet.has(cidNum)) return false;
      if (statusF === "keep" && !keepSet.has(cidNum)) return false;
      if (statusF === "avoid" && !avoidSet.has(cidNum)) return false;
      if (q) {
        const hay = `${c.id} ${c.name} ${c.description || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

  return sortCardPool(rawMatches, sortF);
}

async function renderPrefsTab() {
  const st = hifState.state;
  if (!st) return;
  const plan = (st.selected_plan || "logic").toLowerCase();
  const prefs = st.preferences || {};

  byId("hif-pref-spend-all").checked = Boolean(prefs.spend_all_final_shop ?? true);
  byId("hif-pref-reroll-m").checked = Boolean(prefs.reroll_early_non_exhaust_mental ?? true);
  if (byId("hif-pref-skip-del-mem")) {
    byId("hif-pref-skip-del-mem").checked = Boolean(
      prefs.skip_first_shop_delete_when_memory_covers_trouble ?? true
    );
  }
  if (byId("hif-pref-forbid-first-upg")) {
    byId("hif-pref-forbid-first-upg").checked = Boolean(prefs.forbid_first_shop_upgrade ?? true);
  }
  if (byId("hif-pref-drinks-before-cust")) {
    byId("hif-pref-drinks-before-cust").checked = Boolean(
      prefs.fill_drinks_before_customize_final_shop ?? true
    );
  }

  const renderPillBucket = (listId, cntId, items, fieldName) => {
    const box = byId(listId);
    byId(cntId).textContent = String(items.length);
    box.replaceChildren();
    if (items.length === 0) {
      box.appendChild(makeEl("span", "muted-note", "（空）"));
      return;
    }
    for (const item of items) {
      const pill = makeEl("span", "hif-pref-pill");
      pill.appendChild(makeEl("span", "", `${item.name} (#${item.card_id})`));
      const xBtn = makeEl("button", "hif-pill-x", "✕");
      xBtn.type = "button";
      xBtn.addEventListener("click", () => {
        mutatePrefs((curPrefs) => ({
          [fieldName]: (curPrefs[fieldName] || []).filter((id) => Number(id) !== Number(item.card_id)),
        }));
      });
      pill.appendChild(xBtn);
      box.appendChild(pill);
    }
  };

  renderPillBucket("hif-pref-priority-list", "hif-pref-pri-cnt", prefs.priority_cards || [], "priority_card_ids");
  renderPillBucket("hif-pref-keep-list", "hif-pref-keep-cnt", prefs.keep_cards || [], "keep_card_ids");
  renderPillBucket("hif-pref-avoid-list", "hif-pref-avoid-cnt", prefs.avoid_cards || [], "avoid_card_ids");

  // Card score override weights
  const planCards = await ensurePlanCards(plan);
  const wBox = byId("hif-pref-card-weights-list");
  const cardOverrides = prefs.card_score_overrides || {};
  const wEntries = Object.entries(cardOverrides);
  const wCntEl = byId("hif-pref-weight-cnt");
  if (wCntEl) wCntEl.textContent = String(wEntries.length);
  wBox.replaceChildren();
  if (wEntries.length === 0) {
    wBox.appendChild(makeEl("span", "muted-note", "（暂无自定义单卡数值权重，可在下方搜索卡片设定）"));
  } else {
    for (const [cidStr, deltaVal] of wEntries) {
      const meta = findCardMeta(Number(cidStr));
      const row = makeEl("div", "hif-weight-row");
      row.appendChild(makeEl("span", "", `${meta?.name || `Card#${cidStr}`} (#${cidStr})`));
      const inp = document.createElement("input");
      inp.type = "number";
      inp.min = "-8000";
      inp.max = "8000";
      inp.step = "100";
      inp.value = String(deltaVal);
      inp.addEventListener("change", () => {
        mutatePrefs((curPrefs) => {
          const nextMap = { ...(curPrefs.card_score_overrides || {}), [cidStr]: Number(inp.value || 0) };
          if (nextMap[cidStr] === 0) delete nextMap[cidStr];
          return { card_score_overrides: nextMap };
        });
      });
      const delBtn = makeEl("button", "btn-secondary btn-compact", "✕");
      delBtn.type = "button";
      delBtn.addEventListener("click", () => {
        mutatePrefs((curPrefs) => {
          const nextMap = { ...(curPrefs.card_score_overrides || {}) };
          delete nextMap[cidStr];
          return { card_score_overrides: nextMap };
        });
      });
      row.append(inp, delBtn);
      wBox.appendChild(row);
    }
  }

  // Search results for preference card actions (multi-filter & unlimited!)
  const priSet = new Set((prefs.priority_card_ids || []).map(Number));
  const keepSet = new Set((prefs.keep_card_ids || []).map(Number));
  const avoidSet = new Set((prefs.avoid_card_ids || []).map(Number));
  const resBox = byId("hif-pref-card-results");
  resBox.replaceChildren();
  const cardMatches = getFilteredPrefCards(planCards, st);
  _lastPrefFilteredCards = cardMatches;
  const cntEl = byId("hif-pref-card-count");
  if (cntEl) cntEl.textContent = `匹配 ${cardMatches.length} 张`;

  for (const c of cardMatches) {
    const cidNum = Number(c.id);
    const row = makeEl("div", "hif-pref-search-row");
    const left = makeEl("div", "hif-deck-left");
    if (c.icon_url) {
      const img = document.createElement("img");
      img.src = c.icon_url;
      img.alt = c.name;
      img.width = 32;
      img.height = 32;
      img.className = "hif-mini-icon";
      left.appendChild(img);
    }
    const inf = makeEl("div", "hif-deck-info");
    const tags = [];
    if (priSet.has(cidNum)) tags.push("★高优");
    if (keepSet.has(cidNum)) tags.push("🔒锁卡");
    if (avoidSet.has(cidNum)) tags.push("🚫禁选");
    const tagStr = tags.length > 0 ? ` [${tags.join("/")}]` : "";
    inf.appendChild(makeEl("strong", "", `${c.name} (#${c.id})${tagStr}`));
    inf.appendChild(makeEl("span", "muted-note", `${(c.type || "").toUpperCase()} · ${c.rarity} · ${(c.description || "").slice(0, 42)}`));
    left.appendChild(inf);

    const btns = makeEl("div", "hif-deck-actions");
    const mkAdd = (label, listKey, cls = "") => {
      const b = makeEl("button", `btn-secondary btn-compact ${cls}`.trim(), label);
      b.type = "button";
      b.addEventListener("click", () => {
        mutatePrefs((curPrefs) => {
          const cur = new Set((curPrefs[listKey] || []).map(Number));
          cur.add(cidNum);
          const patch = { [listKey]: [...cur] };
          if (listKey === "priority_card_ids") {
            patch.avoid_card_ids = (curPrefs.avoid_card_ids || []).filter((x) => Number(x) !== cidNum);
          } else if (listKey === "avoid_card_ids") {
            patch.priority_card_ids = (curPrefs.priority_card_ids || []).filter((x) => Number(x) !== cidNum);
            patch.keep_card_ids = (curPrefs.keep_card_ids || []).filter((x) => Number(x) !== cidNum);
          }
          return patch;
        });
      });
      return b;
    };
    const bWeight = makeEl("button", "btn-secondary btn-compact", "⚖+500");
    bWeight.type = "button";
    bWeight.addEventListener("click", () => {
      mutatePrefs((curPrefs) => {
        const curMap = curPrefs.card_score_overrides || {};
        return { card_score_overrides: { ...curMap, [String(c.id)]: Number(curMap[String(c.id)] || 0) + 500 } };
      });
    });
    btns.append(
      mkAdd("★高优", "priority_card_ids"),
      mkAdd("🔒锁卡", "keep_card_ids"),
      mkAdd("🚫禁选", "avoid_card_ids", "hif-btn-danger"),
      bWeight,
    );
    row.append(left, btns);
    resBox.appendChild(row);
  }

  // Drinks grid
  const drinks = await ensurePlanDrinks(plan);
  const drinksGrid = byId("hif-pref-drinks-grid");
  drinksGrid.replaceChildren();
  const prefDrinkSet = new Set((prefs.preferred_drink_ids || []).map(Number));
  const banDrinkSet = new Set((prefs.banned_drink_ids || []).map(Number));
  const drinkOverrides = prefs.drink_score_overrides || {};

  for (const d of drinks) {
    const did = Number(d.id);
    const card = makeEl("div", "hif-drink-pref-card");
    const isPref = prefDrinkSet.has(did);
    const isBan = banDrinkSet.has(did);
    if (isPref) card.classList.add("is-preferred");
    if (isBan) card.classList.add("is-banned");

    const top = makeEl("div", "hif-deck-left");
    if (d.icon_url) {
      const img = document.createElement("img");
      img.src = d.icon_url;
      img.alt = d.name;
      img.width = 40;
      img.height = 40;
      img.className = "hif-mini-icon";
      top.appendChild(img);
    }
    const inf = makeEl("div", "hif-deck-info");
    inf.appendChild(makeEl("strong", "", `#${did} ${d.name} (${d.rarity})`));
    inf.appendChild(makeEl("span", "muted-note", (d.description || "").replace(/\n/g, " / ")));
    top.appendChild(inf);

    const seg = makeEl("div", "hif-drink-seg");
    const mkSegBtn = (lbl, modeKey, active) => {
      const b = makeEl("button", `hif-seg-btn${active ? " is-active" : ""} hif-seg-${modeKey}`, lbl);
      b.type = "button";
      b.addEventListener("click", async () => {
        const nextPref = new Set(prefDrinkSet);
        const nextBan = new Set(banDrinkSet);
        nextPref.delete(did);
        nextBan.delete(did);
        if (modeKey === "prefer") nextPref.add(did);
        if (modeKey === "ban") nextBan.add(did);
        await savePrefs({
          preferred_drink_ids: [...nextPref],
          banned_drink_ids: [...nextBan],
        });
      });
      return b;
    };
    seg.append(
      mkSegBtn("⭐ 优先", "prefer", isPref),
      mkSegBtn("⚪ 默认", "neutral", !isPref && !isBan),
      mkSegBtn("🚫 禁用并丢弃", "ban", isBan),
    );

    const wInp = document.createElement("input");
    wInp.type = "number";
    wInp.min = "-8000";
    wInp.max = "8000";
    wInp.step = "100";
    wInp.className = "hif-drink-weight-input";
    wInp.placeholder = "微调±";
    wInp.value = drinkOverrides[String(did)] ? String(drinkOverrides[String(did)]) : "";
    wInp.title = "单瓶饮料额外评分加减值 (-8000 ~ +8000)";
    wInp.addEventListener("change", async () => {
      const nextMap = { ...drinkOverrides };
      const v = Number(wInp.value || 0);
      if (v === 0) delete nextMap[String(did)];
      else nextMap[String(did)] = v;
      await savePrefs({ drink_score_overrides: nextMap });
    });

    const bot = makeEl("div", "hif-drink-bottom");
    bot.append(seg, wInp);
    card.append(top, bot);
    drinksGrid.appendChild(card);
  }
}

function mutatePrefs(updaterFn) {
  _prefSaveQueue = _prefSaveQueue
    .then(async () => {
      const cur = hifState.state?.preferences || {};
      const partial = updaterFn(cur) || {};
      await savePrefs(partial);
    })
    .catch((err) => {
      console.error("mutatePrefs failed:", err);
    });
  return _prefSaveQueue;
}

async function savePrefs(partial = {}) {
  const cur = hifState.state?.preferences || {};
  const payload = {
    priority_card_ids: partial.priority_card_ids ?? cur.priority_card_ids ?? [],
    avoid_card_ids: partial.avoid_card_ids ?? cur.avoid_card_ids ?? [],
    keep_card_ids: partial.keep_card_ids ?? cur.keep_card_ids ?? [],
    card_score_overrides: partial.card_score_overrides ?? cur.card_score_overrides ?? {},
    preferred_drink_ids: partial.preferred_drink_ids ?? cur.preferred_drink_ids ?? [],
    banned_drink_ids: partial.banned_drink_ids ?? cur.banned_drink_ids ?? [19],
    drink_score_overrides: partial.drink_score_overrides ?? cur.drink_score_overrides ?? {},
    spend_all_final_shop: partial.spend_all_final_shop ?? byId("hif-pref-spend-all")?.checked ?? true,
    reroll_early_non_exhaust_mental:
      partial.reroll_early_non_exhaust_mental ?? byId("hif-pref-reroll-m")?.checked ?? true,
    skip_first_shop_delete_when_memory_covers_trouble:
      partial.skip_first_shop_delete_when_memory_covers_trouble ??
      byId("hif-pref-skip-del-mem")?.checked ??
      true,
    forbid_first_shop_upgrade:
      partial.forbid_first_shop_upgrade ?? byId("hif-pref-forbid-first-upg")?.checked ?? true,
    fill_drinks_before_customize_final_shop:
      partial.fill_drinks_before_customize_final_shop ??
      byId("hif-pref-drinks-before-cust")?.checked ??
      true,
  };
  const res = await hifState.ctx.apiPost("/api/hif/preferences", payload);
  if (res?.state) {
    hifState.state = res.state;
    renderWorkbenchHeader();
    if (hifState.activeTab === "prefs") {
      await renderPrefsTab();
    }
  } else {
    await refreshHifState();
  }
}

async function saveRunConfig() {
  const checkedCtrlMode =
    document.querySelector('input[name="hif-controller-mode"]:checked')?.value || "mumu_ipc";
  const checkedMode = document.querySelector('input[name="hif-loadout-mode"]:checked')?.value || "hybrid";
  const payload = {
    controller_mode: checkedCtrlMode,
    mumu_path: byId("hif-mumu-path")?.value?.trim() || "",
    mumu_instance_index: Number(byId("hif-mumu-index")?.value || 0),
    mumu_display_id: Number(byId("hif-mumu-display-id")?.value || 0),
    humanize_input: Boolean(byId("hif-humanize-input")?.checked ?? true),
    loadout_mode: checkedMode,
    adb_host: byId("hif-adb-host")?.value?.trim() || "127.0.0.1",
    adb_port: Number(byId("hif-adb-port")?.value || 16384),
    scenario_id: byId("hif-scenario-id")?.value || "hif_honsen",
    max_steps: Number(byId("hif-max-steps")?.value || 450),
    delay: Number(byId("hif-delay")?.value ?? 0.5),
    ppo_episodes: Number(byId("hif-ppo-episodes")?.value || 2000),
    ppo_backend: byId("hif-ppo-backend")?.value || "auto",
    ismcts_sims: Number(byId("hif-ismcts-sims")?.value || 64),
    ismcts_backend: byId("hif-ismcts-backend")?.value || "auto",
    stop_on_home_return: Boolean(byId("hif-stop-home")?.checked ?? true),
    async_pretrain_after_shop: Boolean(byId("hif-async-pretrain")?.checked ?? true),
    library_out: byId("hif-library-out")?.value?.trim() || "",
    csv_out: byId("hif-csv-out")?.value?.trim() || "",
    debug_dir: byId("hif-debug-dir")?.value?.trim() || "",
  };
  await hifState.ctx.apiPost("/api/hif/config", payload);
  await refreshHifState();
}

function buildMergedHooksWithForm() {
  const nextHooks = { ...(hifState.state?.card_memory_hooks || {}) };
  const cid = byId("hif-hook-card-select")?.value;
  if (!cid) return { nextHooks, formChanged: false };
  const extraOn = Boolean(byId("hif-hook-extra-use")?.checked);
  const drawOn = Boolean(byId("hif-hook-draw")?.checked);
  const hookEntry = {
    force_initial_hand: Boolean(byId("hif-hook-force-init")?.checked),
    exiles_trouble_on_play: Boolean(byId("hif-hook-exile")?.checked),
    free_extra_use_first_play: extraOn,
    extra_use_limit: extraOn ? Number(byId("hif-hook-extra-limit")?.value || 1) : 0,
    draw_on_play: extraOn && drawOn ? 1 : 0,
  };
  const anyChecked =
    hookEntry.force_initial_hand ||
    hookEntry.exiles_trouble_on_play ||
    hookEntry.free_extra_use_first_play ||
    hookEntry.draw_on_play > 0;
  const prev = nextHooks[String(cid)] || null;
  if (anyChecked) {
    nextHooks[String(cid)] = hookEntry;
    const changed = JSON.stringify(prev) !== JSON.stringify(hookEntry);
    return { nextHooks, formChanged: changed };
  }
  return { nextHooks, formChanged: false };
}

export async function exportHifConfigPayload() {
  if (!hifState.ctx) {
    throw new Error("H.I.F 工作台尚未初始化");
  }
  let statsDirty = false;
  if (hifState.idolStatsDirty) {
    const domStats = readIdolStatsFromDom();
    const prevStats = hifState.state?.idol_stats || {};
    statsDirty = ["vocal", "dance", "visual"].some(
      (k) => Number(domStats[k] ?? 0) !== Number(prevStats[k] ?? 0),
    );
    if (statsDirty) {
      await hifState.ctx.apiPost("/api/hif/loadout", { idol_stats: domStats });
    }
    hifState.idolStatsDirty = false;
  }
  const { nextHooks, formChanged } = hifState.memoryTabSynced
    ? buildMergedHooksWithForm()
    : { nextHooks: {}, formChanged: false };
  const { nextSlots, hasUnsavedChanges } = hifState.memoryTabSynced
    ? collectMemorySlotsFromDom({ commitDirtyDrafts: true })
    : { nextSlots: [], hasUnsavedChanges: false };
  if (formChanged || hasUnsavedChanges) {
    await hifState.ctx.apiPost("/api/hif/memories", {
      ...(formChanged ? { card_memory_hooks: nextHooks } : {}),
      ...(hasUnsavedChanges ? { memory_slots: nextSlots } : {}),
    });
    await refreshHifState({ forceStatsSync: true, forceSlotsRender: true });
  } else if (statsDirty) {
    await refreshHifState({ forceStatsSync: true });
  }
  const data = await hifState.ctx.apiGet("/api/hif/export-library");
  const defaultName = `hif_config_${data.plan || "logic"}_${data.p_idol_id || "custom"}.json`;
  return { data, defaultName };
}

export async function importHifConfigData(data, sourceLabel = "") {
  if (!hifState.ctx) {
    throw new Error("H.I.F 工作台尚未初始化");
  }
  await hifState.ctx.apiPost("/api/hif/import-library", { data });
  await refreshHifState({ forceStatsSync: true, forceSlotsRender: true });
  setStage("workbench");
  const label = sourceLabel ? sourceLabel.split(/[\\/]/).pop() : "JSON";
  hifState.ctx.showToast(`已从 ${label} 导入 H.I.F 配置`);
}

/* ==================== Event Bindings & Public Entry ==================== */
function bindHifEvents() {
  // Stage 1: Profession cards
  for (const card of document.querySelectorAll(".hif-prof-card")) {
    card.addEventListener("click", async () => {
      const plan = card.dataset.plan;
      await hifState.ctx.apiPost("/api/hif/select-idol", { plan, p_idol_id: null, auto_seed_signature: false });
      await refreshHifState({ forceStatsSync: true, forceSlotsRender: true });
    });
  }

  for (const id of ["hif-roster-search", "hif-roster-rarity", "hif-roster-guide-only"]) {
    const el = byId(id);
    if (el) el.addEventListener(id === "hif-roster-search" ? "input" : "change", renderRosterStage);
  }

  byId("btn-hif-skip-idol")?.addEventListener("click", () => {
    setStage("workbench");
    setActiveTab("run");
  });

  byId("btn-hif-back-roster")?.addEventListener("click", () => {
    setStage("roster");
    renderRosterStage();
  });

  const handleImportByFilename = async (selectId) => {
    const filename = byId(selectId)?.value || "";
    if (!filename) {
      hifState.ctx.showToast("请先选择一个本地 produce_library*.json 文件");
      return;
    }
    try {
      await hifState.ctx.apiPost("/api/hif/import-library", { filename });
      await refreshHifState({ forceStatsSync: true, forceSlotsRender: true });
      setStage("workbench");
      hifState.ctx.showToast(`已导入配置 ${filename}`);
    } catch (err) {
      hifState.ctx.showToast(`导入失败: ${err.message}`);
    }
  };
  byId("btn-hif-import-roster")?.addEventListener("click", () => handleImportByFilename("hif-import-select"));
  byId("btn-hif-loadout-import")?.addEventListener("click", () => handleImportByFilename("hif-loadout-import-select"));

  // Save directly into dedicated configs/ subfolder (works in both Browser & Desktop modes)
  byId("btn-hif-save-to-configs")?.addEventListener("click", async () => {
    try {
      const { data, defaultName } = await exportHifConfigPayload();
      const res = await hifState.ctx.apiPost("/api/hif/save-config-file", {
        data,
        filename: defaultName,
      });
      await refreshHifCatalog();
      await refreshHifState();
      hifState.ctx.showToast(`已保存配置至 configs/${res.filename || defaultName}`);
    } catch (err) {
      hifState.ctx.showToast(`保存配置失败: ${err.message}`);
    }
  });

  // File upload JSON import & export
  byId("btn-hif-export-json")?.addEventListener("click", async () => {
    try {
      const { data, defaultName } = await exportHifConfigPayload();
      if (hifState.ctx?.desktop?.enabled) {
        const saved = await hifState.ctx.desktop.apiPost("/api/desktop/save-json", {
          data,
          default_name: defaultName,
        });
        if (!saved.cancelled) {
          const fname = (saved.path || defaultName).split(/[\\/]/).pop();
          await refreshHifCatalog();
          hifState.ctx.showToast(`已导出 H.I.F 配置：${fname}`);
        }
        return;
      }
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = defaultName;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      hifState.ctx.showToast("已导出 H.I.F 配置 JSON");
    } catch (err) {
      hifState.ctx.showToast(`导出失败: ${err.message}`);
    }
  });

  byId("hif-import-file-input")?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const data = JSON.parse(text);
      await importHifConfigData(data, file.name);
    } catch (err) {
      hifState.ctx.showToast(`文件解析失败: ${err.message}`);
    } finally {
      e.target.value = "";
    }
  });

  // Sub-tabs
  for (const btn of document.querySelectorAll(".hif-subtab")) {
    btn.addEventListener("click", () => setActiveTab(btn.dataset.hifTab));
  }

  // Launch / Stop buttons (sticky + Tab 1)
  const toggleRun = async () => {
    const running = Boolean(hifState.state?.running);
    try {
      if (running) {
        await hifState.ctx.apiPost("/api/hif/stop");
        hifState.ctx.showToast("已请求停止 H.I.F 自动化");
      } else {
        const { nextHooks, formChanged } = hifState.memoryTabSynced
          ? buildMergedHooksWithForm()
          : { nextHooks: {}, formChanged: false };
        const { nextSlots, hasUnsavedChanges } = hifState.memoryTabSynced
          ? collectMemorySlotsFromDom({ commitDirtyDrafts: true })
          : { nextSlots: [], hasUnsavedChanges: false };
        if (formChanged || hasUnsavedChanges) {
          await hifState.ctx.apiPost("/api/hif/memories", {
            ...(formChanged ? { card_memory_hooks: nextHooks } : {}),
            ...(hasUnsavedChanges ? { memory_slots: nextSlots } : {}),
          });
        }
        if (hifState.idolStatsDirty) {
          const domStatsStart = readIdolStatsFromDom();
          const prevStatsStart = hifState.state?.idol_stats || {};
          if (["vocal", "dance", "visual"].some((k) => Number(domStatsStart[k] ?? 0) !== Number(prevStatsStart[k] ?? 0))) {
            await hifState.ctx.apiPost("/api/hif/loadout", { idol_stats: domStatsStart });
          }
          hifState.idolStatsDirty = false;
        }
        await saveRunConfig();
        await hifState.ctx.apiPost("/api/hif/start");
        hifState.ctx.showToast("H.I.F 自动化任务已启动！");
      }
      await refreshHifState({ forceStatsSync: true, forceSlotsRender: true });
    } catch (err) {
      hifState.ctx.showToast(`操作失败: ${err.message}`);
    }
  };
  byId("btn-hif-launch")?.addEventListener("click", toggleRun);
  byId("btn-hif-launch-main")?.addEventListener("click", toggleRun);

  for (const r of document.querySelectorAll('input[name="hif-controller-mode"]')) {
    r.addEventListener("change", async () => {
      syncControllerModePanels(r.value);
      try {
        await saveRunConfig();
        hifState.ctx.showToast(`输入控制模式已切换为 ${CONTROLLER_MODE_LABEL[r.value] || r.value}`);
      } catch (err) {
        hifState.ctx.showToast(`切换控制模式失败: ${err.message}`);
      }
    });
  }

  byId("btn-hif-detect-mumu")?.addEventListener("click", async () => {
    const btn = byId("btn-hif-detect-mumu");
    const statusEl = byId("hif-mumu-detect-status");
    if (btn) btn.disabled = true;
    if (statusEl) statusEl.textContent = "正在探测本机 MuMu 安装目录与实例…";
    try {
      const mumuPath = byId("hif-mumu-path")?.value?.trim() || "";
      const res = await hifState.ctx.apiPost("/api/hif/mumu-instances", { mumu_path: mumuPath || null });
      if (!res.ok) {
        const msg = "未检测到本机 MuMu IPC DLL，请手动填写 MuMu 安装目录。";
        if (statusEl) statusEl.textContent = msg;
        hifState.ctx.showToast(msg);
      } else {
        const insts = Array.isArray(res.instances) ? res.instances : [];
        const started = insts.filter((it) => it.is_android_started || it.is_process_started);
        const instSummary = insts.length
          ? insts
              .map((it) => {
                const st = it.is_android_started ? "运行中" : "未启动";
                const kl = it.app_keptlive === true ? " · 后台保活已开启" : "";
                return `#${it.index} ${it.name}(${st}${kl})`;
              })
              .join(" / ")
          : "未查到实例列表（可直接尝试实例 0）";
        const msg = `已定位 IPC DLL (${res.mumu_root}) · 实例: ${instSummary}`;
        if (statusEl) statusEl.textContent = msg;
        if (started.length && byId("hif-mumu-index")) {
          byId("hif-mumu-index").value = String(started[0].index);
        }
        hifState.ctx.showToast(
          started.length
            ? `已探测到运行中的 MuMu 实例 #${started[0].index}`
            : "已定位 MuMu IPC DLL，请先启动模拟器"
        );
      }
    } catch (err) {
      if (statusEl) statusEl.textContent = `探测失败: ${err.message}`;
      hifState.ctx.showToast(`探测失败: ${err.message}`);
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  for (const r of document.querySelectorAll('input[name="hif-loadout-mode"]')) {
    r.addEventListener("change", async () => {
      try {
        await saveRunConfig();
        hifState.ctx.showToast(`录入模式已切换为 ${LOADOUT_MODE_SHORT[r.value] || r.value}`);
      } catch (err) {
        hifState.ctx.showToast(`切换失败: ${err.message}`);
      }
    });
  }

  byId("hif-ppo-backend")?.addEventListener("change", async (e) => {
    const val = e.target.value || "auto";
    try {
      await saveRunConfig();
      hifState.ctx.showToast(`PPO 训练后端已切换为 ${PPO_BACKEND_LABELS[val] || val}`);
    } catch (err) {
      hifState.ctx.showToast(`切换 PPO 后端失败: ${err.message}`);
      await refreshHifState();
    }
  });

  byId("hif-ismcts-backend")?.addEventListener("change", async (e) => {
    const val = e.target.value || "auto";
    try {
      await saveRunConfig();
      hifState.ctx.showToast(`SO-ISMCTS 搜索后端已切换为 ${ISMCTS_BACKEND_LABELS[val] || val}`);
    } catch (err) {
      hifState.ctx.showToast(`切换 SO-ISMCTS 后端失败: ${err.message}`);
      await refreshHifState();
    }
  });

  byId("btn-hif-save-config")?.addEventListener("click", async () => {
    try {
      await saveRunConfig();
      hifState.ctx.showToast("运行配置已保存");
    } catch (err) {
      hifState.ctx.showToast(`保存失败: ${err.message}`);
    }
  });

  byId("btn-hif-preview-adb")?.addEventListener("click", async () => {
    const btn = byId("btn-hif-preview-adb");
    if (btn) btn.disabled = true;
    try {
      await saveRunConfig();
      const res = await hifState.ctx.apiPost("/api/hif/preview");
      hifState.ctx.showToast(res.message || "已刷新实机截图");
    } catch (err) {
      hifState.ctx.showToast(`预览抓取失败: ${err.message}`);
    } finally {
      if (btn) btn.disabled = false;
      await refreshHifState();
    }
  });

  byId("btn-hif-clear-logs")?.addEventListener("click", async () => {
    await hifState.ctx.apiPost("/api/hif/logs/clear");
    await refreshHifState();
  });

  // Loadout tab controls
  byId("btn-hif-seed-sig")?.addEventListener("click", async () => {
    await saveLoadout({ seed_signature: true });
    hifState.ctx.showToast("已重新载入角色固有卡与固有道具");
  });
  byId("btn-hif-clear-deck")?.addEventListener("click", async () => {
    await saveLoadout({ deck_ids: [] });
    hifState.ctx.showToast("已清空卡组");
  });
  byId("btn-hif-save-loadout")?.addEventListener("click", async () => {
    await saveLoadout();
    hifState.ctx.showToast("已保存技能卡、三维与道具配置");
  });
  for (const statId of ["hif-stat-vo", "hif-stat-da", "hif-stat-vi"]) {
    const statEl = byId(statId);
    if (statEl) {
      statEl.addEventListener("input", () => {
        hifState.idolStatsDirty = true;
        renderStatOrderBadge();
      });
      statEl.addEventListener("change", async () => {
        hifState.idolStatsDirty = true;
        renderStatOrderBadge();
        await saveLoadout();
      });
    }
  }

  byId("btn-hif-add-custom-pitem")?.addEventListener("click", async () => {
    const nm = byId("hif-new-pitem-name")?.value?.trim();
    if (!nm) {
      hifState.ctx.showToast("请输入 P 道具名称");
      return;
    }
    const newItem = {
      name: nm,
      canonical_name: nm,
      mode: byId("hif-new-pitem-mode")?.value || "stage",
      source_type: byId("hif-new-pitem-source")?.value || "pIdol",
      rarity: "SSR",
      description: byId("hif-new-pitem-desc")?.value?.trim() || "",
    };
    const next = [...(hifState.state?.p_items || []), newItem];
    byId("hif-new-pitem-name").value = "";
    byId("hif-new-pitem-desc").value = "";
    await saveLoadout({ p_items: next });
    hifState.ctx.showToast(`已添加 P 道具：${nm}`);
  });

  byId("hif-pitem-filter-q")?.addEventListener("input", renderPItemPresets);
  byId("hif-pitem-filter-source")?.addEventListener("change", renderPItemPresets);

  for (const id of [
    "hif-card-picker-q",
    "hif-card-picker-type",
    "hif-card-picker-cat",
    "hif-card-picker-rarity",
    "hif-card-picker-up",
    "hif-card-picker-sort",
  ]) {
    const el = byId(id);
    if (el) el.addEventListener(id === "hif-card-picker-q" ? "input" : "change", renderCardPicker);
  }

  byId("btn-hif-cust-save")?.addEventListener("click", async () => {
    const cid = hifState.editingCustCardId;
    if (!cid) return;
    const levels = {};
    document.querySelectorAll("#hif-cust-official-wrap .hif-cust-level-select").forEach((sel) => {
      const lv = Number(sel.value || 0);
      if (lv > 0 && sel.dataset.custId) {
        levels[String(sel.dataset.custId)] = lv;
      }
    });
    const modifiers = {
      force_initial_hand: Boolean(byId("hif-cust-mod-fih")?.checked),
      remove_limit: Boolean(byId("hif-cust-mod-nolimit")?.checked),
      cost_reduction: Number(byId("hif-cust-mod-cost")?.value || 0),
      score_delta: Number(byId("hif-cust-mod-score")?.value || 0),
      good_impression_delta: Number(byId("hif-cust-mod-gi")?.value || 0),
      motivation_delta: Number(byId("hif-cust-mod-mot")?.value || 0),
      genki_delta: Number(byId("hif-cust-mod-genki")?.value || 0),
      good_condition_delta: Number(byId("hif-cust-mod-gc")?.value || 0),
      concentration_delta: Number(byId("hif-cust-mod-conc")?.value || 0),
      full_power_charge_delta: Number(byId("hif-cust-mod-fp")?.value || 0),
    };
    const nextCusts = { ...(hifState.state?.card_customizations || {}) };
    nextCusts[String(cid)] = { levels, modifiers };
    await saveLoadout({ card_customizations: nextCusts });
    byId("hif-card-cust-dialog")?.close();
    hifState.ctx.showToast(`已保存 #${cid} 的卡牌自定义强化`);
  });

  byId("btn-hif-cust-clear")?.addEventListener("click", async () => {
    const cid = hifState.editingCustCardId;
    if (!cid) return;
    const nextCusts = { ...(hifState.state?.card_customizations || {}) };
    delete nextCusts[String(cid)];
    await saveLoadout({ card_customizations: nextCusts });
    byId("hif-card-cust-dialog")?.close();
    hifState.ctx.showToast(`已清除 #${cid} 的卡牌强化配置`);
  });

  // Memory tab controls
  byId("hif-hook-card-select")?.addEventListener("change", (e) => {
    loadHookFormForCard(e.target.value);
  });

  byId("btn-hif-apply-hook")?.addEventListener("click", async () => {
    const cid = byId("hif-hook-card-select")?.value;
    if (!cid) {
      hifState.ctx.showToast("请选择目标技能卡");
      return;
    }
    const extraOn = Boolean(byId("hif-hook-extra-use")?.checked);
    const drawOn = Boolean(byId("hif-hook-draw")?.checked);
    const hookEntry = {
      force_initial_hand: Boolean(byId("hif-hook-force-init")?.checked),
      exiles_trouble_on_play: Boolean(byId("hif-hook-exile")?.checked),
      free_extra_use_first_play: extraOn,
      extra_use_limit: extraOn ? Number(byId("hif-hook-extra-limit")?.value || 1) : 0,
      draw_on_play: extraOn && drawOn ? 1 : 0,
    };
    const nextHooks = { ...(hifState.state?.card_memory_hooks || {}) };
    nextHooks[String(cid)] = hookEntry;
    await hifState.ctx.apiPost("/api/hif/memories", { card_memory_hooks: nextHooks });
    await refreshHifState();
    hifState.ctx.showToast("已添加/更新技能卡回忆效果");
  });

  const saveMemorySlotsFromDom = async ({ includeHooks = false } = {}) => {
    const { nextSlots } = collectMemorySlotsFromDom({ commitDirtyDrafts: true });
    const payload = { memory_slots: nextSlots };
    if (includeHooks) {
      const { nextHooks } = buildMergedHooksWithForm();
      payload.card_memory_hooks = nextHooks;
    }
    await hifState.ctx.apiPost("/api/hif/memories", payload);
    await refreshHifState({ forceSlotsRender: true });
    const passiveCnt = (hifState.state?.memory_passives || []).length;
    const hookCnt = Object.keys(hifState.state?.card_memory_hooks || {}).length;
    return { passiveCnt, hookCnt };
  };

  byId("btn-hif-save-memories")?.addEventListener("click", async () => {
    const { hookCnt, passiveCnt } = await saveMemorySlotsFromDom({ includeHooks: true });
    hifState.ctx.showToast(`已保存回忆配置（${hookCnt} 条技能回忆效果，${passiveCnt} 条开局词条）`);
  });

  byId("btn-hif-save-slots")?.addEventListener("click", async () => {
    const { passiveCnt } = await saveMemorySlotsFromDom({ includeHooks: false });
    hifState.ctx.showToast(`已保存 4 枚回忆槽位（当前生效 ${passiveCnt} 条开局词条）`);
  });

  // Preferences tab controls & multi-dimensional card filters
  byId("hif-pref-card-q")?.addEventListener("input", renderPrefsTab);
  for (const fid of [
    "hif-pref-card-type",
    "hif-pref-card-cat",
    "hif-pref-card-rarity",
    "hif-pref-card-up",
    "hif-pref-card-effect",
    "hif-pref-card-status",
    "hif-pref-card-sort",
  ]) {
    byId(fid)?.addEventListener("change", renderPrefsTab);
  }
  byId("btn-hif-pref-reset-filter")?.addEventListener("click", () => {
    if (byId("hif-pref-card-q")) byId("hif-pref-card-q").value = "";
    if (byId("hif-pref-card-type")) byId("hif-pref-card-type").value = "all";
    if (byId("hif-pref-card-cat")) byId("hif-pref-card-cat").value = "usable";
    if (byId("hif-pref-card-rarity")) byId("hif-pref-card-rarity").value = "all";
    if (byId("hif-pref-card-up")) byId("hif-pref-card-up").value = "all";
    if (byId("hif-pref-card-effect")) byId("hif-pref-card-effect").value = "all";
    if (byId("hif-pref-card-status")) byId("hif-pref-card-status").value = "all";
    if (byId("hif-pref-card-sort")) byId("hif-pref-card-sort").value = "rarity_desc";
    renderPrefsTab();
  });
  byId("btn-hif-pref-bulk-avoid")?.addEventListener("click", async () => {
    const idsToAdd = (_lastPrefFilteredCards || []).map((c) => Number(c.id)).filter((n) => n > 0);
    if (idsToAdd.length === 0) {
      hifState.ctx.showToast("当前筛选列表为空");
      return;
    }
    if (idsToAdd.length > 30 && !window.confirm(`确认将当前筛选出的全部 ${idsToAdd.length} 张卡牌一次性加入「避坑禁选卡」吗？`)) {
      return;
    }
    const addSet = new Set(idsToAdd);
    await mutatePrefs((curPrefs) => {
      const nextAvoid = new Set((curPrefs.avoid_card_ids || []).map(Number));
      for (const id of idsToAdd) nextAvoid.add(id);
      return {
        avoid_card_ids: [...nextAvoid],
        priority_card_ids: (curPrefs.priority_card_ids || []).filter((x) => !addSet.has(Number(x))),
        keep_card_ids: (curPrefs.keep_card_ids || []).filter((x) => !addSet.has(Number(x))),
      };
    });
    hifState.ctx.showToast(`已将 ${idsToAdd.length} 张筛选卡牌加入避坑禁选（当前共 ${(hifState.state?.preferences?.avoid_card_ids || []).length} 张）`);
  });
  byId("btn-hif-clear-priority")?.addEventListener("click", () => mutatePrefs(() => ({ priority_card_ids: [] })));
  byId("btn-hif-clear-keep")?.addEventListener("click", () => mutatePrefs(() => ({ keep_card_ids: [] })));
  byId("btn-hif-clear-avoid")?.addEventListener("click", () => mutatePrefs(() => ({ avoid_card_ids: [] })));
  byId("btn-hif-clear-weights")?.addEventListener("click", () => mutatePrefs(() => ({ card_score_overrides: {} })));
  byId("btn-hif-save-prefs")?.addEventListener("click", async () => {
    await savePrefs();
    hifState.ctx.showToast("已保存全部选卡与饮料偏好");
  });
  for (const id of [
    "hif-pref-spend-all",
    "hif-pref-reroll-m",
    "hif-pref-skip-del-mem",
    "hif-pref-forbid-first-upg",
    "hif-pref-drinks-before-cust",
  ]) {
    byId(id)?.addEventListener("change", async () => {
      await savePrefs();
    });
  }
  byId("btn-hif-reset-prefs")?.addEventListener("click", async () => {
    await hifState.ctx.apiPost("/api/hif/preferences", {
      priority_card_ids: [],
      avoid_card_ids: [],
      keep_card_ids: [],
      card_score_overrides: {},
      preferred_drink_ids: [],
      banned_drink_ids: [19],
      drink_score_overrides: {},
      spend_all_final_shop: true,
      reroll_early_non_exhaust_mental: true,
      skip_first_shop_delete_when_memory_covers_trouble: true,
      forbid_first_shop_upgrade: true,
      fill_drinks_before_customize_final_shop: true,
    });
    await refreshHifState();
    hifState.ctx.showToast("已恢复默认培育偏好（默认禁用并丢弃 #19 青汁）");
  });
}

export async function refreshHifCatalog() {
  if (!hifState.ctx) return;
  try {
    hifState.planCardsCache.clear();
    hifState.planDrinksCache.clear();
    hifState.catalog = await hifState.ctx.apiGet("/api/hif/catalog");
    renderRosterStage();
  } catch (_) {
    // Non-fatal
  }
}

export async function refreshHifState(options = {}) {
  if (!hifState.ctx) return;
  try {
    const st = await hifState.ctx.apiGet("/api/hif/state");
    hifState.state = st;
    if (st.selected_plan) {
      await Promise.all([ensurePlanCards(st.selected_plan), ensurePlanDrinks(st.selected_plan)]);
    }
    renderRosterStage();
    renderWorkbenchHeader();
    renderRunTab();
    // Always keep Tab 2 stat inputs & priority badge synced with backend state even when Tab 2 is hidden
    syncIdolStatsDom(st, { force: Boolean(options.forceStatsSync) });
    if (hifState.activeTab === "loadout") await renderLoadoutTab();
    if (hifState.activeTab === "memory") {
      await renderMemoryTab(options);
      hifState.memoryTabSynced = true;
    } else if (options.forceSlotsRender) {
      hifState.memoryTabSynced = false;
      const slotsGrid = byId("hif-memory-slots-grid");
      if (slotsGrid) slotsGrid.replaceChildren();
    }
    if (hifState.activeTab === "prefs") await renderPrefsTab();
  } catch (err) {
    hifState.ctx.showToast(`加载 H.I.F 工作台失败: ${err.message}`);
  }
}

export async function initHifWorkbench(ctx) {
  hifState.ctx = ctx;
  bindHifEvents();
  try {
    hifState.catalog = await ctx.apiGet("/api/hif/catalog");
    await refreshHifState({ forceStatsSync: true, forceSlotsRender: true });
    if (hifState.state?.selected_p_idol_id || (hifState.state?.deck_ids || []).length > 0) {
      setStage("workbench");
    } else {
      setStage("roster");
    }
  } catch (err) {
    ctx.showToast(`初始化 H.I.F 目录失败: ${err.message}`);
  }
}
