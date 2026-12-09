const sim = require("../game.simulation.cjs");
const {createTeacher,rankedActions} = require("./l6-search.cjs");
const baseModel = require("./l6-local/model.json");

const features = ["points","lead","followGain","peakLead","canClose","lastSeatClose","rivalReady",
  "peakAgainstReply","discountLead","wild","stackLead","boardRank","buy","evolve","reserve","prior"];

function followGain(board,seat) {
  if (board.victoryResolved || board.currentPlayerIndex!==seat) return 0;
  const player=board.players[seat];
  let best=0;
  for (const a of sim.enumerateActions(board)) {
    if (a.type!=="buy" && a.type!=="evolve") continue;
    const card=a.source==="market" ? board.market.slotsByLevel[a.level][a.slot] : player.reserved[a.slot];
    const base=a.type==="evolve" ? player.hand.find(c=>c.id===a.baseId) : null;
    best=Math.max(best,card.point-(base?.point || 0));
  }
  return best;
}

function actionRows(game) {
  if (game.players.length!==2 || game.victoryResolved) return [];
  if (!game.endTriggered && sim.rankPlayers(game)[0].trophies<14) return [];
  const actions=sim.enumerateActions(game);
  if (actions.length<2 || actions.length>40) return [];
  const seat=game.currentPlayerIndex;
  const prior=rankedActions(game);
  return Array.from(actions,a=>{
    const child=sim.simulateGameAction(game,a.id);
    const ranking=sim.rankPlayers(child);
    const own=ranking.find(p=>p.index===seat), rival=ranking.find(p=>p.index!==seat);
    const stats=sim.threatFeatures(child,seat,ranking);
    const gain=followGain(child,seat);
    const peak=own.trophies+gain;
    const closes=child.endTriggered || peak>=18;
    const last=child.victoryResolved || (closes && seat===1 && child.currentPlayerIndex===seat);
    const rivalReady=last ? 0 : sim.threatFeatures(child,rival.index,ranking)[11]*5;
    return {id:a.id,x:[own.trophies/18,(own.trophies-rival.trophies)/6,gain/6,
      (peak-rival.trophies)/6,Number(closes),Number(last),(rivalReady/6),
      (peak-rival.trophies-rivalReady)/6,stats[8],stats[10],(own.penalty-rival.penalty)/5,
      Number(ranking[0].index===seat),Number(a.type==="buy"),Number(a.type==="evolve"),
      Number(a.type==="reserve"),1-prior.indexOf(a.id)/(actions.length-1)]};
  });
}

function score(row,weights) {
  return row.x.reduce((sum,v,i)=>sum+v*weights[i],0);
}

function pick(rows,weights) {
  let best=rows[0],value=score(best,weights);
  for (const row of rows.slice(1)) {
    const candidate=score(row,weights);
    if (candidate>value) { best=row; value=candidate; }
  }
  return best.id;
}

function createEndgameStudent(model) {
  if (model.version!==1 || JSON.stringify(model.features)!==JSON.stringify(features) ||
      model.weights.length!==features.length || !model.weights.every(Number.isFinite)) throw Error("Invalid endgame ranker");
  const fixed=createTeacher(baseModel,4);
  return game=>{
    const rows=actionRows(game);
    return rows.length ? pick(rows,model.weights) : fixed(game);
  };
}
module.exports={features,actionRows,score,pick,createEndgameStudent};
