const assert=require("node:assert/strict");
const sim=require("../../game.simulation.cjs");
const {rankedActions,stateFeatures}=require("../l6-search.cjs");
const {reference}=require("../l6-public-student.cjs");
const weights=require("../l6-local/model.json").weights;

function nextAction(board,seat) {
  if(board.currentPlayerIndex!==seat) return rankedActions(board)[0];
  const scores=reference(sim.prepareDecision(board,3).input);
  return scores.reduce((a,b)=>a.value>=b.value?a:b).id;
}

function snapshot(b,seat) {
  const ranked=sim.rankPlayers(b);
  const features=Array.from(stateFeatures(b,seat));
  const p=b.players[seat];
  const cards=[...Object.values(b.market.slotsByLevel).flat(),...p.reserved].filter(Boolean);
  return {features:Object.fromEntries(sim.threatFeatureNames.map((name,i)=>[name,features[i]])),
    score:b.victoryResolved?Number(ranked[0].index===seat):sim.valueProbability(weights,features),
    ranking:Array.from(ranked,r=>({seat:r.index,trophies:r.trophies,under:r.penalty,faces:r.trophyCards})),
    pool:[...b.tokenPool],tokens:[...p.tokens],hand:p.hand.map(c=>({id:c.id,reward:c.reward})),
    targets:cards.map(c=>({id:c.id,points:c.point,ready:sim.canAfford(p,c),shortageBeforeWild:sim.costDeficit(c,p)})),
    legalEvolution:b.currentPlayerIndex===seat?sim.enumerateActions(b).filter(a=>a.type==="evolve").map(a=>a.id):null,
    closing:!!b.endTriggered,terminal:!!b.victoryResolved};
}

function trace(root,seat,first) {
  const b=structuredClone(root), events=[], horizons={};
  let pre=snapshot(b,seat);
  while(!b.victoryResolved && b.history.length<600) {
    const id=events.length?nextAction(b,seat):first;
    const event=sim.applyGameAction(b,id);
    const post=snapshot(b,seat),depth=events.length+1;
    const prior=pre.ranking.find(r=>r.seat===seat),now=post.ranking.find(r=>r.seat===seat);
    events.push({depth,event,rank:post.ranking.map(r=>r.seat),points:now.trophies,
      pointsDelta:now.trophies-prior.trophies,triggered:!pre.closing&&post.closing,
      rivalRemovedReadyCard:event.seat!==seat && event.source==="market" && pre.targets.some(c=>c.id===event.cardId&&c.ready),
      state:post});
    if(depth===10 || depth===20) horizons[depth]=post;
    pre=post;
  }
  assert.ok(b.victoryResolved);
  return {first,winner:sim.rankPlayers(b)[0].index,events,ten:horizons[10]||pre,twenty:horizons[20]||pre};
}

function replay(job,record) {
  if(!record) return {...job,available:false};
  const {seed,n,seat,step,observations}=record;
  const decision=observations.l4.source, board=sim.createSimulation(n,seed);
  for(let i=0;i<step;i++) sim.applyGameAction(board,nextAction(board,seat));
  assert.equal(board.currentPlayerIndex,seat);
  const branches=[...new Set([decision.id10,decision.id20,decision.bestId])].map(id=>{
    const b=trace(board,seat,id),i=record.slate.indexOf(id);
    assert.equal(Number(b.winner===seat),record.sourceLabels[i]);
    assert.equal(b.ten.score,record.sourceScores[i].l4d10);
    assert.equal(b.twenty.score,record.sourceScores[i].l4d20);
    return b;
  });
  return {...job,available:true,seed,n,seat,step,phase:record.phase,decision,root:snapshot(board,seat),branches};
}
module.exports={nextAction,replay,trace};
