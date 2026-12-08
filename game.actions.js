// Browser adapter: resolve the player's selection, present it and call the rules engine.
let pendingAnimation = null;

function resetBoardInteraction() {
  boardRequest++;
  cancelAiDecision();
  pendingAnimation = null;
  if (ui.pendingMasterBallConfirm) resolveMasterBallConfirmation(false);
  closeModals({ force: true });
  clearSelections();
}

function syncReturnDialog() {
  if (!state.perTurn.returning || !currentPlayer()) return;
  const required = totalTokensOfPlayer(currentPlayer()) - 10;
  if (required <= 0) return;
  if (ui.tokenReturn?.playerIndex === state.currentPlayerIndex && ui.tokenReturn.required === required) return;
  ui.tokenReturn = { playerIndex: state.currentPlayerIndex, required, selected: [0,0,0,0,0,0] };
  renderTokenReturnModal();
  showModal(el.tokenReturnModal);
}

function animateBoardAction(action) {
  const seat = state.currentPlayerIndex;
  const moves = [];
  const colors = [...(action.colors || [])];
  if (action.type === "take2") colors.push(colors[0]);
  const reserving = action.type === "reserve" || action.type === "reserveMaster";
  if (reserving && state.tokenPool[Ball.master_ball] > 0) colors.push(Ball.master_ball);
  for (const color of colors) {
    moves.push({ start: document.querySelector(`.token-chip[data-color="${color}"]`), target: findPlayerTokenSlot(seat, color) });
  }
  const animations = [animateTokenBatch(moves)];
  if (action.source) {
    const source = action.source === "reserved" ? findPlayerZone(seat, ".reserve-zone") : document;
    const className = action.source === "reserved" ? ".mini-card" : ".market-card";
    const start = source?.querySelector(`${className}[data-card-id="${action.cardId}"]`);
    const target = findPlayerZone(seat, reserving ? ".reserve-zone .zone-items" : ".hand-zone .zone-items");
    const offset = reserving ? calculateReserveSlotOffset(target, currentPlayer().reserved.length) : {};
    animations.push(animateCardMove(start, target, 800, offset));
  }
  return Promise.all(animations);
}

async function playBoardAction(action) {
  if (pendingAnimation || ui.pendingMasterBallConfirm || !action) return false;
  const game = state;
  const revision = game.revision;
  const player = currentPlayer();
  const confirmBuy = action.type === "buy" && shouldConfirmMasterBallForBuy(state.currentPlayerIndex, cardForAction(game, action));
  const confirmEvolution = action.type === "evolve" && shouldConfirmMasterBallForEvolution(
    state.currentPlayerIndex, player.hand.find(c => c.id === action.baseId));
  if (confirmBuy || confirmEvolution) {
    const allowed = await requestMasterBallConfirmation(state.currentPlayerIndex, () => true);
    if (!allowed || game !== state || revision !== state.revision) return false;
  }

  const lock = {};
  pendingAnimation = lock;
  try {
    const animation = animateBoardAction(action);
    const triggered = game.endTriggered;
    applyGameAction(game, action.id);
    if (game.victoryResolved) game.sessionEndedAt ??= new Date().toISOString();
    if (action.type === "return") closeModals({ force: true });
    clearSelections();
    ui.errorMessage = "";
    await animation;
    if (game !== state) return false;
    renderAll();
    if (!triggered && game.endTriggered) toast("终局已触发，将在本轮结束时结算");
    if (game.victoryResolved) showVictoryModal(rankPlayers(game)[0]);
    return true;
  } finally {
    if (pendingAnimation === lock) pendingAnimation = null;
    maybeAutoPlay();
  }
}

function playSelection(type) {
  let selected;
  if (type === "end") {
    selected = enumerateActions(state).find(a => a.type === "end" || a.type === "skip");
  } else {
    const reserved = ui.selectedReservedCard;
    const colors = [...ui.selectedTokenColors].sort((a,b) => a-b).join(",");
    selected = enumerateActions(state).find(a => {
      if (type === "reserve" && a.type === "reserveMaster") return true;
      if (type !== a.type) return false;
      if (a.colors) return a.colors.join(",") === colors;
      if (a.type === "return") return a.counts.join(",") === ui.tokenReturn?.selected.join(",");
      if (reserved && type !== "reserve") {
        return a.source === "reserved" && reserved.playerIndex === state.currentPlayerIndex && a.cardId === reserved.cardId;
      }
      return a.source === "market" && a.cardId === ui.selectedMarketCardId;
    });
  }
  if (!selected) {
    const hints = {
      take2: "请选择一种供应至少有 4 枚的普通球。",
      take3: "请选择 3 种有供应的普通球；不足 3 种时选择全部可用颜色。",
      buy: "请选择可支付的展示牌或自己的保留牌。",
      reserve: "请选择可保留的 1–3 级展示牌；保留区已满时需要有大师球供应。",
      evolve: "请选择能为自己的手牌支付进化费用的展示牌或保留牌。",
      return: "请选择本次需要归还的标记数量。",
      end: "请先完成主要行动；完全无行动时才可跳过。",
    };
    toast(hints[type], { type: "error" });
    return Promise.resolve(false);
  }
  return playBoardAction(selected);
}

function actionTake3Different(){ return playSelection("take3"); }
function actionTake2Same(){ return playSelection("take2"); }
function actionReserve(){ return playSelection("reserve"); }
function actionBuy(){ return playSelection("buy"); }
function actionEvolve(){ return playSelection("evolve"); }
function confirmTokenReturn(){ return playSelection("return"); }
function endTurn(){ return playSelection("end"); }
