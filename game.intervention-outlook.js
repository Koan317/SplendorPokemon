// Compare the visible options left by two tied moves. Unknown refills stay unknown.
const OPTION_GROUPS = ["best","buy","evolve","reserve","take","discountAccess","pointAccess"];
const OUTLOOK_FEATURES = [...INTERVENTION_FEATURES,
  ...["own","rival"].flatMap(side => OPTION_GROUPS.map(group => side+"Next/"+group))];

function visibleOptions(board,seat,score) {
  const finished = board.victoryResolved || (board.endTriggered && seat < board.currentPlayerIndex);
  if (finished) return OPTION_GROUPS.map(() => 0);
  // Measure access on this snapshot, independently for each seat, without guessing intervening moves.
  const active = seat === board.currentPlayerIndex;
  const useCurrentPhase = active && (board.endTriggered || !board.perTurn.primaryAction ||
    board.perTurn.returning || totalTokensOfPlayer(board.players[seat]) > 10);
  const perTurn = useCurrentPhase ? board.perTurn : {primaryAction:null,evolved:false};
  const view = {...board,currentPlayerIndex:seat,perTurn};
  const {input} = prepareDecision(view,2);
  const scores = score(input);
  const options = {best:0,buy:0,evolve:0,reserve:0,take:0,discountAccess:0,pointAccess:0};
  for (const [i,a] of input.actions.entries()) {
    const v = scores[i].value;
    options.best = Math.max(options.best,v);
    const group = a.type.startsWith("take") ? "take" : a.type;
    if (["buy","evolve","reserve","take"].includes(group)) options[group] = Math.max(options[group],v);
    if (a.type === "buy" || a.type === "evolve") {
      const card = a.source === "reserved" ? board.players[seat].reserved[a.slot] : board.market.slotsByLevel[a.level][a.slot];
      options.discountAccess += card.reward?.number || 0;
      options.pointAccess += card.point;
    }
  }
  return OPTION_GROUPS.map(k => options[k]);
}

function interventionOutlook(input,proposal,score) {
  const board = publicCounterfactualBoard(input);
  const before = simulateGameAction(board,proposal.baseId);
  const after = simulateGameAction(board,proposal.selectedId);
  const x = interventionFeatures(input,proposal);
  for (const seat of [input.observation.seat,proposal.target]) {
    const control = visibleOptions(before,seat,score);
    visibleOptions(after,seat,score).forEach((v,i) => x.push(v-control[i]));
  }
  return x;
}
