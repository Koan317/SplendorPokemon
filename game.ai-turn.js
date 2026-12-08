// Schedule one browser action per decision. Each completion rechecks the active board.
let activeAiDecision = null;
let lastAiDecision = null;
function cancelAiDecision() {
  activeAiDecision?.abort();
  activeAiDecision = null;
}

function maybeAutoPlay() {
  const seat = state.currentPlayerIndex;
  const difficulty = getPlayerAiLevel(currentPlayer(), seat);
  if (activeAiDecision || pendingAnimation || ui.pendingMasterBallConfirm || state.victoryResolved || difficulty < 0) return;
  const controller = new AbortController();
  activeAiDecision = controller;
  const game = state;
  async function run() {
    await wait(AI_DELAY_MS);
    if (controller.signal.aborted || game !== state || seat !== state.currentPlayerIndex ||
        difficulty !== getPlayerAiLevel(currentPlayer(), seat)) return;
    const ticket = prepareDecision(game, difficulty);
    // P2 keeps the legacy heuristic for L2–L5; P3 validates the first-legal rule policy.
    const result = await decideGameAction(ticket.input, scoreLegacyActions, controller.signal);
    if (controller.signal.aborted || !decisionIsCurrent(state, ticket) ||
        difficulty !== getPlayerAiLevel(currentPlayer(), seat)) return;
    lastAiDecision = { seat, revision: ticket.revision, reason: result.reason, actionId: result.action?.id };
    if (result.action) await playBoardAction(result.action);
  }
  run().catch(error => {
    console.error("AI 回合失败", error);
    if (game === state) showStatusMessage("AI 回合失败：" + error.message, { type: "error" });
    controller.abort();
  }).finally(() => {
    if (activeAiDecision === controller) {
      activeAiDecision = null;
      if (!controller.signal.aborted) maybeAutoPlay();
    }
  });
}
