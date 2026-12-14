// Rank the incumbent's three highest-scoring legal choices by learned differences in final wins.
const OWN_PAIR_FEATURES = [...OWN_FEATURES,"baseProbability","capture","evolution","reservation",
  "takeDifferent","takeSame","readySafePoints","affordableChoices","earlyCapturedDiscount","lateCapturedPoints"];

function ownFinalists(input,base,limit=3) {
  const rows = ownActionRows(input);
  const n = input.observation.playerCount;
  const scores = rows.map(r => ({id:r.id,value:r.terminalWin ?? valueProbability(base.weights[n],r.x)}));
  const order = rows.map((r,i) => i).sort((a,b) => scores[b].value-scores[a].value).slice(0,limit);
  if (order.length<2 || rows[order[0]].terminalWin !== null) return {scores,options:[]};
  const board = publicCounterfactualBoard(input);
  const seat = board.currentPlayerIndex;
  const rivals = board.players.filter((_,i) => i!==seat);
  const options = [];
  for (const [position,i] of order.entries()) {
    if (rows[i].terminalWin !== null) continue;
    const action = input.actions[i];
    const next = projectOwnAction(board,action);
    const player = next.players[seat];
    const market = Object.values(next.market.slotsByLevel).flat().filter(Boolean);
    let safePoints = 0, ready = 0;
    if (!next.endTriggered || (next.currentPlayerIndex===seat && !next.perTurn.primaryAction)) {
      for (const card of [...market,...player.reserved]) {
        if (!canAfford(player,card)) continue;
        ready++;
        if (player.reserved.includes(card) || !rivals.some(p => canAfford(p,card))) {
          safePoints=Math.max(safePoints,card.point);
        }
      }
    }
    const capture = action.type==="buy" || action.type==="evolve";
    const target = capture ? cardForAction(board,action) : null;
    const urgency = Math.min(1,Math.max(...board.players.map(p => p.trophies))/18);
    const x = [...rows[i].x,scores[i].value,Number(action.type==="buy"),Number(action.type==="evolve"),
      Number(action.type.startsWith("reserve")),Number(action.type==="take3"),Number(action.type==="take2"),
      safePoints/5,ready/10,(1-urgency)*(target?.reward?.number || 0),urgency*(target?.point || 0)/5];
    options.push({index:i,id:action.id,rank:position+1,x});
  }
  return {scores,options};
}

function adjustOwnPairScores(scores,options,model,n) {
  if (!model.mix[n] || options.length<2) return scores;
  const first = options[0];
  const anchor = scores[first.index].value;
  for (const other of options.slice(1)) {
    const gain = other.x.reduce((s,v,i) => s+model.weights[n][i]*(v-first.x[i]),0);
    const value = scores[other.index].value;
    scores[other.index].value = Math.max(1e-9,Math.min(1-1e-9,value+model.mix[n]*(anchor+gain-value)));
  }
  return scores;
}

function createOwnPairScorer(model,base) {
  const baseScore = createOwnValueScorer(base);
  if (model?.version!==1 || model.difficulty!==3 ||
      JSON.stringify(model.features)!==JSON.stringify(OWN_PAIR_FEATURES) ||
      ![2,3,4].every(n => Number.isFinite(model.mix?.[n]) && model.mix[n]>=0 && model.mix[n]<=1 &&
        Array.isArray(model.weights?.[n]) && model.weights[n].length===OWN_PAIR_FEATURES.length &&
        model.weights[n].every(Number.isFinite))) throw new RangeError("Invalid L4 pair model");
  return input => {
    const n = input.observation.playerCount;
    if (model.mix[n]===0) return baseScore(input);
    const {scores,options} = ownFinalists(input,base);
    return adjustOwnPairScores(scores,options,model,n);
  };
}
