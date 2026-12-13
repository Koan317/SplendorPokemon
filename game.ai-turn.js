// Schedule one browser action per decision. Each completion rechecks the active board.
let activeAiDecision = null;
let lastAiDecision = null;
const scoreBrowserAction = createGameScorer(PUBLISHED_MODEL_PATHS, async file => {
  if (file === "cards.json") return loadCardLibrary();
  const response = await fetch(file, {signal: AbortSignal.timeout(5000)});
  if (!response.ok) throw new Error("Model unavailable: " + response.status);
  return response.json();
});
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
    const result = await decideGameAction(ticket.input, scoreBrowserAction, controller.signal);
    if (controller.signal.aborted || !decisionIsCurrent(state, ticket) ||
        difficulty !== getPlayerAiLevel(currentPlayer(), seat)) return;
    lastAiDecision = { seat, revision: ticket.revision, reason: result.reason, ruleId: result.ruleId, actionId: result.action?.id };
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
