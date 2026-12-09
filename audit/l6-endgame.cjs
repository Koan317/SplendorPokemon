const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const {isMainThread,parentPort,workerData} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const {solveEndgame,limits} = require("../training/l6-endgame.cjs");
const model = require("../training/l6-local/model.json");
const {createTeacher} = require("../training/l6-search.cjs");
const {baseline} = require("../training/l6-pilot.cjs");
const {freshSeeds} = require("./l6-pruning-pairs.cjs");
const {runSeedShards} = require("../training/seed-workers.cjs");
const fixed = createTeacher(model,4);

function inspect(seed,l6Seat) {
  const game = sim.createSimulation(2,seed);
  const positions = [];
  let triggerStep;
  while (!game.victoryResolved && game.history.length < 600) {
    const seat = game.currentPlayerIndex;
    const move = l6Seat===null || seat===l6Seat ? fixed(game) : baseline(game);
    const alreadyTriggered = game.endTriggered;
    if (game.endTriggered && sim.enumerateActions(game).length>1) audit(game,"final");
    sim.applyGameAction(game,move);
    if (!alreadyTriggered && game.endTriggered) triggerStep=game.history.length-1;
  }
  assert.ok(game.victoryResolved);
  assert.ok(Number.isInteger(triggerStep));
  const replay = sim.createSimulation(2,seed);
  let preceding;
  for (let step=0;step<=triggerStep;step++) {
    const event=game.history[step];
    if (step===triggerStep) {
      if (sim.enumerateActions(replay).length>1) audit(replay,"trigger");
    } else if (l6Seat===null && event.seat!==game.history[triggerStep].seat &&
        !replay.perTurn.primaryAction && sim.enumerateActions(replay).length>1) {
      preceding=structuredClone(replay);
    }
    sim.applyGameAction(replay,event.id);
  }
  if (preceding) audit(preceding,"preceding",3);
  function audit(board,phase,entryPlies=1) {
    const reference = fixed(board);
    const proof = solveEndgame(board,{entryPlies});
    const chosen = proof.actions.find(a=>a.id===reference);
    assert.ok(chosen);
    positions.push({phase,step:board.history.length,turn:board.turn,entryPlies,reference,...proof});
  }
  return {seed,l6Seat,trajectory:game.history.map(e=>e.id),winner:sim.rankPlayers(game)[0].index,positions};
}

function summarize(positions) {
  const result = {positions:positions.length,actionWins:0,actionLosses:0,actionUnknown:0,
    mixed:0,missedWins:0,chosenUnknownWithWin:0,allWin:0,allLose:0,fullyLabelled:0};
  for (const p of positions) {
    const wins = p.actions.filter(a=>a.winner===p.seat).length;
    const losses = p.actions.filter(a=>a.winner===1-p.seat).length;
    const unknown = p.actions.length-wins-losses;
    const chosen = p.actions.find(a=>a.id===p.reference);
    result.actionWins+=wins; result.actionLosses+=losses; result.actionUnknown+=unknown;
    result.mixed+=Number(wins>0 && losses>0);
    result.missedWins+=Number(wins>0 && chosen.winner===1-p.seat);
    result.chosenUnknownWithWin+=Number(wins>0 && chosen.winner===null);
    result.fullyLabelled+=Number(unknown===0);
    result.allWin+=Number(wins===p.actions.length);
    result.allLose+=Number(losses===p.actions.length);
  }
  return result;
}

async function main() {
  const exclude = [...require("./l6-opening-matches.json").groups.map(g=>g.seed),
    ...require("./l6-lower-ranks.json").seeds,...require("./l6-third-matches.json").groups.map(g=>g.seed),
    ...require("./l6-pruning-pairs.json").ordinarySeeds];
  const seeds = freshSeeds(1260907,64,exclude);
  const mirrorSeeds = freshSeeds(1260908,64,[...seeds,...exclude]);
  const jobs = [...seeds.flatMap(seed=>[0,1].map(seat=>({seed,seat}))),...mirrorSeeds.map(seed=>({seed,seat:null}))];
  const games = await runSeedShards(__filename,jobs,Math.min(24,os.availableParallelism()));
  const summary = {};
  for (const [name,mirror] of [["vsL3",false],["selfPlay",true]]) {
    const positions = games.filter(g=>(g.l6Seat===null)===mirror).flatMap(g=>g.positions);
    summary[name] = Object.fromEntries(["final","trigger","preceding"].map(phase=>[phase,summarize(positions.filter(p=>p.phase===phase))]));
  }
  const modelHash = createHash("sha256").update(JSON.stringify(model)).digest("hex");
  const file = path.join(__dirname,"l6-endgame.json");
  fs.writeFileSync(file+"."+process.pid,JSON.stringify({limits,modelHash,seeds,mirrorSeeds,summary,games})+"\n");
  fs.renameSync(file+"."+process.pid,file);
  console.log(JSON.stringify(summary));
}
if (require.main===module) {
  if (isMainThread) main().catch(error=>{console.error(error);process.exitCode=1;});
  else parentPort.postMessage(workerData.map(({seed,seat})=>inspect(seed,seat)));
}
module.exports = {inspect,summarize};
