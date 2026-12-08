// 弹窗显示与交互

const ensureModalOverlay = () => {
  if (el.modalOverlay) return el.modalOverlay;
  const overlay = document.createElement("div");
  overlay.id = "modalOverlay";
  overlay.className = "modal-overlay hidden";
  document.body.appendChild(overlay);
  el.modalOverlay = overlay;
  return overlay;
};

function showModal(modal){
  if (ui.tokenReturn && modal !== el.tokenReturnModal) return;
  document.querySelectorAll(".modal").forEach(m => m.classList.add("hidden"));
  if (!modal) return;
  el.modalOverlay.classList.remove("hidden");
  document.body.classList.add("modal-open");
  modal.classList.remove("hidden");
}

function closeModals({ force = false } = {}){
  if (ui.tokenReturn && !force) return;
  if (ui.pendingMasterBallConfirm) {
    ui.pendingMasterBallConfirm.resolve(false);
    ui.pendingMasterBallConfirm = null;
  }
  if (force) ui.tokenReturn = null;
  document.querySelectorAll(".modal").forEach(m => m.classList.add("hidden"));
  el.modalOverlay.classList.add("hidden");
  document.body.classList.remove("modal-open");
  ui.handPreviewPlayerIndex = null;
}

function openHandModal(playerIndex){
  ui.handPreviewPlayerIndex = playerIndex;
  renderHandModal(playerIndex);
  showModal(el.handModal);
}

function renderHandModal(playerIndex = ui.handPreviewPlayerIndex){
  if (!el.handModalBody) return;
  if (playerIndex === null || playerIndex === undefined) return;
  const player = state.players[playerIndex];
  if (!player) return;

  el.handModalTitle.textContent = `${player.name} 的卡牌`;
  el.handModalBody.innerHTML = "";

  const groups = groupCardsByReward(player.hand);
  const order = [...BALL_NAMES.map((_, i) => i), -1];
  const sections = [];

  for (const color of order){
    const list = groups[color] || [];
    if (!list.length) continue;
    const isCurrentPlayer = playerIndex === state.currentPlayerIndex;

    const section = document.createElement("div");
    section.className = "hand-group";

    const title = document.createElement("div");
    title.className = "hand-group-title";
    title.textContent = color >= 0 ? `${BALL_NAMES[color]} 奖励` : "未分类";
    section.appendChild(title);

    const grid = document.createElement("div");
    grid.className = "hand-group-grid";
    list.forEach(card => {
      const highlight = isCurrentPlayer && canCurrentPlayerEvolveCard(card) ? "glow-silver" : "";
      grid.appendChild(renderCardStack(card, { highlightClass: highlight }));
    });

    section.appendChild(grid);
    sections.push({ color, section });
  }

  const coloredSections = sections.filter(s => s.color >= 0);
  const colorKinds = coloredSections.length;
  const needsTwoColumns = colorKinds === 4 || colorKinds === 5;

  el.handModalBody.classList.toggle("two-column", needsTwoColumns);

  if (needsTwoColumns){
    const leftCol = document.createElement("div");
    leftCol.className = "hand-modal-column";
    const rightCol = document.createElement("div");
    rightCol.className = "hand-modal-column";

    coloredSections.forEach((entry, idx) => {
      const target = idx < 3 ? leftCol : rightCol;
      target.appendChild(entry.section);
    });

    sections.filter(s => s.color < 0).forEach(entry => rightCol.appendChild(entry.section));

    el.handModalBody.appendChild(leftCol);
    el.handModalBody.appendChild(rightCol);
  }else if (sections.length){
    sections.forEach(entry => el.handModalBody.appendChild(entry.section));
  }

  if (!sections.length){
    const hint = document.createElement("div");
    hint.className = "empty-hint";
    hint.textContent = "暂无卡牌";
    el.handModalBody.appendChild(hint);
  }

  requestAnimationFrame(applyHandStackingLayout);
}

function applyHandStackingLayout(){
  if (!el.handModalBody) return;

  const handModalContent = el.handModal?.querySelector?.(".hand-modal-content");
  const handModalStyles = handModalContent ? getComputedStyle(handModalContent) : null;
  const handBodyStyles = el.handModalBody ? getComputedStyle(el.handModalBody) : null;

  const cardWidth = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--card-w")) || 160;
  const normalGap = 10;

  const modalMaxWidth = Math.floor(window.innerWidth * 0.8);
  const contentPadding = handModalStyles
    ? (parseFloat(handModalStyles.paddingLeft || "0") + parseFloat(handModalStyles.paddingRight || "0"))
    : 40;
  const isTwoColumn = el.handModalBody.classList.contains("two-column");
  const columnGap = isTwoColumn
    ? (parseFloat(handBodyStyles?.columnGap || handBodyStyles?.gap || "0") || 0)
    : 0;

  const columns = Array.from(el.handModalBody.querySelectorAll(".hand-modal-column"));

  const grids = el.handModalBody.querySelectorAll(".hand-group-grid");

  let widestNormal = 0;
  const columnWidths = columns.length ? Array(columns.length).fill(0) : [0];
  grids.forEach(grid => {
    const stacks = grid.querySelectorAll(".card-stack");
    if (!stacks.length) return;

    const totalNormal = stacks.length * cardWidth + (stacks.length - 1) * normalGap;
    widestNormal = Math.max(widestNormal, totalNormal);

    const columnIndex = columns.length ? columns.findIndex(col => col.contains(grid)) : 0;
    if (columnIndex >= 0){
      columnWidths[columnIndex] = Math.max(columnWidths[columnIndex], totalNormal);
    }
  });

  if (handModalContent){
    const combinedColumnWidth = columnWidths.reduce((sum, w) => sum + w, 0);
    const desiredContentWidth = combinedColumnWidth + columnGap * Math.max(columnWidths.length - 1, 0);
    const desired = Math.min(modalMaxWidth, Math.max(360, desiredContentWidth + contentPadding));
    handModalContent.style.width = `${desired}px`;
    handModalContent.style.maxWidth = `${modalMaxWidth}px`;
  }

  grids.forEach(grid => {
    grid.classList.remove("stacked");
    grid.style.removeProperty("--hand-stack-overlap");
    grid.style.removeProperty("min-width");

    const stacks = grid.querySelectorAll(".card-stack");
    if (stacks.length <= 1) return;

    const normalWidth = stacks.length * cardWidth + (stacks.length - 1) * normalGap;
    const modalWidth = handModalContent?.getBoundingClientRect().width || modalMaxWidth;
    const effectiveColumns = columns.length || 1;
    const widthPerColumn = Math.max(
      (modalWidth - contentPadding - columnGap * Math.max(effectiveColumns - 1, 0)) / effectiveColumns,
      0
    );

    const fitsWithinCap = normalWidth <= widthPerColumn;
    if (fitsWithinCap){
      grid.style.minWidth = `${normalWidth}px`;
      return;
    }

    const spacing = (Math.max(widthPerColumn, cardWidth) - cardWidth) / (stacks.length - 1);
    const overlap = spacing - cardWidth;

    grid.classList.add("stacked");
    grid.style.setProperty("--hand-stack-overlap", `${overlap}px`);
  });
}

function groupCardsByReward(cards){
  const groups = {};
  cards.forEach(card => {
    const color = card?.reward?.ball_color ?? -1;
    if (!groups[color]) groups[color] = [];
    groups[color].push(card);
  });
  return groups;
}

function handleTokenReturnSelection(btn){
  if (!ui.tokenReturn) return;
  const color = Number(btn.dataset.color);
  if (!Number.isInteger(color)) return;

  const selectedTotal = ui.tokenReturn.selected.reduce((a,b)=>a+b,0);
  if (btn.classList.contains("selected")){
    btn.classList.remove("selected");
    ui.tokenReturn.selected[color] = Math.max(0, ui.tokenReturn.selected[color] - 1);
  }else{
    if (selectedTotal >= ui.tokenReturn.required) return;
    btn.classList.add("selected");
    ui.tokenReturn.selected[color] += 1;
  }

  updateTokenReturnInfo();
}

function updateTokenReturnInfo(){
  if (!ui.tokenReturn) return;
  const ctx = ui.tokenReturn;
  const player = state.players[ctx.playerIndex];
  if (!player) return;

  const selectedTotal = ctx.selected.reduce((a,b)=>a+b,0);
  if (el.tokenReturnInfo){
    el.tokenReturnInfo.textContent = `你持有 ${totalTokensOfPlayer(player)} 个精灵球标记，需要归还 ${ctx.required} 个（已选择 ${selectedTotal}/${ctx.required}）`;
  }
  if (el.btnConfirmTokenReturn){
    el.btnConfirmTokenReturn.disabled = selectedTotal !== ctx.required;
  }
}

function renderTokenReturnModal(){
  if (!ui.tokenReturn || !el.tokenReturnList) return;
  const ctx = ui.tokenReturn;
  const player = state.players[ctx.playerIndex];
  if (!player){
    ui.tokenReturn = null;
    closeModals({ force: true });
    return;
  }

  el.tokenReturnList.innerHTML = "";
  player.tokens.forEach((count, color) => {
    for (let i=0;i<count;i++){
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "token-mini token-return-chip";
      btn.dataset.color = String(color);

      const img = document.createElement("img");
      img.src = BALL_IMAGES[color];
      img.alt = BALL_NAMES[color];
      btn.appendChild(img);

      btn.addEventListener("click", () => handleTokenReturnSelection(btn));
      el.tokenReturnList.appendChild(btn);
    }
  });

  updateTokenReturnInfo();
}

function requestMasterBallConfirmation(playerIndex, proceed){
  if (!el.masterBallConfirmModal) return ensurePromise(proceed());
  return new Promise(resolve => {
    ui.pendingMasterBallConfirm = { proceed, resolve };
    showModal(el.masterBallConfirmModal);
  });
}

function resolveMasterBallConfirmation(confirmed){
  if (!ui.pendingMasterBallConfirm) return;
  const { proceed, resolve } = ui.pendingMasterBallConfirm;
  ui.pendingMasterBallConfirm = null;
  if (!confirmed){
    closeModals();
    resolve(false);
    return;
  }
  closeModals();
  ensurePromise(proceed()).then(resolve);
}

function cheatAdjustToken(playerIndex, color, delta){
  const player = state.players[playerIndex];
  if (!player) return;
  if (delta > 0){
    if (state.tokenPool[color] <= 0) return;
    state.tokenPool[color] -= 1;
    player.tokens[color] += 1;
  } else if (delta < 0){
    if (player.tokens[color] <= 0) return;
    state.tokenPool[color] += 1;
    player.tokens[color] -= 1;
  }

  state.revision++;
  renderAll();
}

function renderCheatModal(){
  if (!el.cheatTokenList || !el.cheatPlayerSelect) return;
  const maxIndex = Math.max(0, state.players.length - 1);
  const selectedIndex = Math.min(Math.max(ui.cheatPlayerIndex ?? 0, 0), maxIndex);
  ui.cheatPlayerIndex = selectedIndex;

  el.cheatPlayerSelect.innerHTML = "";
  state.players.forEach((p, idx) => {
    const option = document.createElement("option");
    option.value = String(idx);
    option.textContent = `${idx + 1}号：${p.name}`;
    el.cheatPlayerSelect.appendChild(option);
  });
  el.cheatPlayerSelect.value = String(selectedIndex);

  const player = state.players[selectedIndex];
  if (!player) return;

  el.cheatTokenList.innerHTML = "";

  BALL_NAMES.forEach((name, color) => {
    const poolDepleted = state.tokenPool[color] <= 0;
    const wrap = document.createElement("div");
    wrap.className = "cheat-token-row";
    wrap.dataset.color = String(color);

    const info = document.createElement("div");
    info.className = "cheat-token-info";

    const img = document.createElement("img");
    img.src = BALL_IMAGES[color];
    img.alt = name;
    img.loading = "lazy";
    img.className = poolDepleted ? "depleted" : "";
    info.appendChild(img);

    const label = document.createElement("div");
    label.className = "cheat-token-label";
    label.textContent = name;
    info.appendChild(label);

    const counts = document.createElement("div");
    counts.className = "cheat-token-counts";
    counts.innerHTML = `
      <span>玩家：${player.tokens[color]}</span>
      <span>供应：${state.tokenPool[color]}</span>
    `;
    info.appendChild(counts);

    wrap.appendChild(info);

    const controls = document.createElement("div");
    controls.className = "cheat-token-controls";

    const incDisabled = poolDepleted;
    const decDisabled = player.tokens[color] <= 0;

    const inc = document.createElement("button");
    inc.type = "button";
    inc.className = "cheat-arrow up" + (incDisabled ? " disabled" : "");
    inc.textContent = "▲";
    inc.disabled = incDisabled;
    inc.title = incDisabled ? "供应区无可用精灵球标记" : "增加玩家该色标记";
    inc.addEventListener("click", () => cheatAdjustToken(selectedIndex, color, +1));

    const dec = document.createElement("button");
    dec.type = "button";
    dec.className = "cheat-arrow down" + (decDisabled ? " disabled" : "");
    dec.textContent = "▼";
    dec.disabled = decDisabled;
    dec.title = decDisabled ? "玩家没有该色精灵球标记" : "减少玩家该色标记";
    dec.addEventListener("click", () => cheatAdjustToken(selectedIndex, color, -1));

    controls.appendChild(inc);
    controls.appendChild(dec);
    wrap.appendChild(controls);

    el.cheatTokenList.appendChild(wrap);
  });
}

function showVictoryModal(winner){
  if (!winner){
    toast("未找到胜利者", { type: "error" });
    return;
  }

  if (el.victoryWinnerName){
    el.victoryWinnerName.textContent = `${winner.player.name} 获胜！`;
  }

  if (el.victoryDetails){
    const sessionDuration = formatSessionDuration(getSessionElapsedMs());
    el.victoryDetails.innerHTML = `
      <div>奖杯数：${winner.trophies}</div>
      <div>倒扣手牌数：${winner.penalty}</div>
      <div>正面朝上卡牌数：${winner.trophyCards}</div>
      <div>对局时长：${sessionDuration}</div>
    `;
  }

  if (el.victoryModal){
    showModal(el.victoryModal);
  }else{
    toast(`终局结算：${winner.player.name} 获胜！（奖杯数：${winner.trophies}）`);
  }
}
