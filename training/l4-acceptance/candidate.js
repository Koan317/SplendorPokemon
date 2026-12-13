// Pure policy. The only per-turn argument is the L4 decision input.
function l4RemainingCards(library, observation) {
  const seen = new Set();
  function visit(card) {
    if (!card) return;
    seen.add(card.id);
    for (const base of card.underCards || card.stackedCards || card.consumedCards || []) visit(base);
  }
  Object.values(observation.market).flat().forEach(visit);
  for (const player of observation.players) [...player.hand,...player.reserved].forEach(visit);
  for (const event of observation.history || []) {
    for (const id of [event.cardId,event.baseId,event.revealedCardId]) if (id) seen.add(id);
  }
  return Object.fromEntries(Object.entries(library).map(([level,cards])=>
    [level,cards.filter(c=>!seen.has(c.id))]));
}

// Compare the target's best immediately available trophy gain on visible
// cards. A projected refill is uncertain and belongs in the expectation only.
function l4VisibleGain(api,board,seat) {
  if (board.victoryResolved || (board.endTriggered && seat<board.currentPlayerIndex)) return 0;
  const view = {...board,currentPlayerIndex:seat,perTurn:{primaryAction:null,evolved:false}};
  const player = view.players[seat];
  let best = 0;
  for (const a of api.enumerateActions(view)) {
    if (a.type!=="buy" && a.type!=="evolve") continue;
    const card = a.source==="market" ? view.market.slotsByLevel[a.level][a.slot] : player.reserved[a.slot];
    const base = a.type==="evolve" ? player.hand.find(c=>c.id===a.baseId).point : 0;
    best = Math.max(best,card.point-base);
  }
  return best;
}

// Finish only the acting player's turn on a private, deck-free projection.
// Both lines use the same own policy, with no recursive interference.
function l4EndOfTurn(api,board,actor,policy) {
  const continuation = [];
  while (!board.victoryResolved && board.currentPlayerIndex===actor) {
    const {input} = api.prepareDecision(board,3);
    const action = input.actions.length===1 ? input.actions[0] :
      policy(input).reduce((a,b)=>a.value>=b.value?a:b);
    api.applyGameAction(board,action.id);
    continuation.push(action.id);
  }
  return continuation;
}

function createL4Candidate(api, assets, cards) {
  const {base,pair,capacity,threat} = assets;
  const paired = api.createOwnPairScorer(pair,base);
  if (JSON.stringify(capacity.features)!==JSON.stringify(api.capacityFeatures) ||
      JSON.stringify(threat.features)!==JSON.stringify(api.threatFeatureNames) ||
      threat.version!==1 || threat.difficulty!==3 ||
      threat.weights.length!==api.threatFeatureNames.length || !threat.weights.every(Number.isFinite)) {
    throw new RangeError("Invalid L4 assets");
  }
  const four = api.createCapacityScorer(capacity.network,base,pair,Infinity);
  const library = {};
  const ids = new Set();
  for (const [i,key] of ["level_1","level_2","level_3","rare","legend"].entries()) {
    library[i+1] = cards[key].map(c=>{
      const id = c.md5 || c.id;
      if (!id || ids.has(id)) throw new RangeError("Invalid public card library");
      ids.add(id);
      return {...c,id,level:i+1};
    });
  }
  const probability = (board,seat,ranked)=>
    api.valueProbability(threat.weights,api.threatFeatures(board,seat,ranked));

  return function scoreL4(input,{interference=true,trace}={}) {
    if (input.difficulty!==3) throw new RangeError("Expected L4");
    const policy = input.observation.playerCount===4 ? four : paired;
    const own = policy(input);
    if (!interference) return own;
    let unseen, refillCases = 0;
    // scoreInterference builds a deck-free board. Only a hypothetical market
    // action leaves an empty slot and a single new public history event.
    function estimate(board,seat,ranked) {
      const action = board.history?.[0];
      if (action?.source!=="market") return probability(board,seat,ranked);
      unseen ??= l4RemainingCards(library,input.observation);
      const pool = unseen[action.level];
      if (!pool.length) return probability(board,seat,ranked);
      refillCases+=pool.length;
      const slots = board.market.slotsByLevel[action.level];
      let mean = 0, count = 0;
      // This is a private projection. The new card cannot affect current rank.
      try {
        for (const card of pool) {
          slots[action.slot] = card;
          // A constant probability must stay identical across deck sizes.
          mean+=(probability(board,seat,ranked)-mean)/++count;
        }
      } finally { slots[action.slot] = null; }
      return mean;
    }
    let proposal;
    const scores = api.scoreInterference(input,own,estimate,event=>{ proposal = event; });
    if (!proposal) return own;
    const event = {...proposal,refillCases};
    if (event.selectedId!==event.baseId) {
      const board = api.publicCounterfactualBoard(input);
      const baseLine = api.simulateGameAction(board,event.baseId);
      const selectedLine = api.simulateGameAction(board,event.selectedId);
      const gain = line=>l4VisibleGain(api,line,event.target);
      event.baseGain = gain(baseLine);
      event.selectedGain = gain(selectedLine);
      if (event.selectedGain<event.baseGain) {
        event.baseContinuation = l4EndOfTurn(api,baseLine,board.currentPlayerIndex,policy);
        event.selectedContinuation = l4EndOfTurn(api,selectedLine,board.currentPlayerIndex,policy);
        event.baseEndGain = gain(baseLine);
        event.selectedEndGain = gain(selectedLine);
      }
      if (event.selectedGain>=event.baseGain || event.selectedEndGain>=event.baseEndGain) {
        trace?.({...event,selectedId:event.baseId,after:event.baseAfter,blocked:false});
        return own;
      }
    }
    trace?.(event);
    return scores;
  };
}
if (typeof module!=="undefined") module.exports = {createL4Candidate,l4RemainingCards,l4VisibleGain,l4EndOfTurn};
