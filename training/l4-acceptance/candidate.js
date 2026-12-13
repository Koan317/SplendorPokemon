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
    const own = (input.observation.playerCount===4 ? four : paired)(input);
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
      let total = 0;
      // This is a private projection. The new card cannot affect current rank.
      try {
        for (const card of pool) {
          slots[action.slot] = card;
          total+=probability(board,seat,ranked);
        }
      } finally { slots[action.slot] = null; }
      return total/pool.length;
    }
    return api.scoreInterference(input,own,estimate,
      trace ? event=>trace({...event,refillCases}) : undefined);
  };
}
if (typeof module!=="undefined") module.exports = {createL4Candidate,l4RemainingCards};
