// Offline two-seat experiment. The planner never receives the opponent's name.
const sim = require("../../game.simulation.cjs");
const {opponentId} = require("../shallow-rules/worker.cjs");
const {rule,winner} = require("../l6-routes/replan.cjs");

const arms = {
  legacy:{self:"R4+",adapt:false},
  history:{self:"R4+",adapt:true},
  self:{self:"L3",adapt:false},
  joint:{self:"L3",adapt:true}
};

function evidence() {
  return {seen:0,L3:0,L4:0,correct:0};
}

// Count only public, completed, non-forced opposing choices. Both published
// scorers receive their ordinary filtered observations at the pre-action state.
async function observe(counts,board,played) {
  if (sim.enumerateActions(board).length<2) return;
  const predicted = predict(counts,true);
  for (const name of ["L3","L4"]) {
    if (await opponentId(name,board)===played) {
      counts[name]++;
      if (predicted===name) counts.correct++;
    }
  }
  counts.seen++;
}

function predict(counts,adapt) {
  return adapt && counts.L4>counts.L3 ? "L4" : "L3";
}

function select(options,original,seat) {
  const base = options.find(a=>a.id===original);
  if (!base) throw Error("R4+ action missing from legal slate");
  return base.winner===seat ? original : options.find(a=>a.winner===seat)?.id ?? original;
}

async function finish(root,id,self,reply) {
  const b = sim.simulateGameAction(root,id), seat = root.currentPlayerIndex;
  const moves = [id];
  while (!b.victoryResolved && b.history.length<600) {
    const policy = b.currentPlayerIndex===seat ? self : reply;
    const next = policy==="R4+" ? await rule(b) : await opponentId(policy,b);
    sim.applyGameAction(b,next);
    moves.push(next);
  }
  return {id,moves,winner:winner(b)};
}

async function forecast(board,self,reply) {
  const original = await rule(board), options = [];
  for (const {id} of sim.enumerateActions(board)) options.push(await finish(board,id,self,reply));
  return {original,options};
}

module.exports = {arms,evidence,observe,predict,select,finish,forecast};
