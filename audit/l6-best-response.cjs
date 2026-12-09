const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const assert = require("node:assert/strict");
const {isMainThread,parentPort,workerData} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const {inspect} = require("./l6-endgame.cjs");
const {solveEndgame} = require("../training/l6-endgame.cjs");
const {createTeacher} = require("../training/l6-search.cjs");
const {createEndgameStudent} = require("../training/l6-endgame-policy.cjs");
const {runSeedShards} = require("../training/seed-workers.cjs");
const {freshSeeds} = require("./l6-pruning-pairs.cjs");
const baseModel = require("../training/l6-local/model.json");
const studentModel = require("../training/l6-endgame-student/model.json");
const policies = {fixed:createTeacher(baseModel,4),student:createEndgameStudent(studentModel)};

function auditSeed(seed) {
  const game = inspect(seed,null);
  const board = sim.createSimulation(2,seed);
  const roots = new Map(game.positions.map(p=>[p.step,p]));
  const positions = [];
  for (const move of game.trajectory) {
    const root = roots.get(board.history.length);
    if (root) {
      const {seat,step,phase,entryPlies,winner} = root;
      const row = {seat,step,phase,entryPlies,winner};
      for (const [name,policy] of Object.entries(policies)) {
        const restricted = solveEndgame(board,{entryPlies,rootPolicy:policy});
        const [action] = restricted.actions;
        const optimum = root.actions.find(a=>a.id===action.id);
        assert.ok(optimum);
        if (restricted.winner===seat) assert.notEqual(winner,1-seat);
        // A proven refutation is one concrete opponent line against this deterministic policy.
        if (restricted.winner===1-seat) {
          const leaf = structuredClone(board);
          for (const id of action.line) {
            if (leaf.currentPlayerIndex===seat) assert.equal(id,policy(leaf));
            sim.applyGameAction(leaf,id);
          }
          assert.ok(leaf.victoryResolved);
          assert.equal(sim.rankPlayers(leaf)[0].index,1-seat);
        }
        row[name] = {id:action.id,firstMoveWinner:optimum.winner,winner:restricted.winner,
          line:action.line,cutoffs:restricted.cutoffs};
      }
      positions.push(row);
    }
    sim.applyGameAction(board,move);
  }
  return {seed,positions};
}

async function main() {
  const training = require("../training/l6-endgame-student/report.json");
  const seeds = freshSeeds(1260910,96,[...Object.values(training.splits).flat(),...training.priorTrainingSeeds,
    ...require("./l6-opening-matches.json").groups.map(g=>g.seed),...require("./l6-lower-ranks.json").seeds,
    ...require("./l6-third-matches.json").groups.map(g=>g.seed),...require("./l6-pruning-pairs.json").ordinarySeeds]);
  // The known regression is a separate replay, excluded from the new-seed summary.
  const results = await runSeedShards(__filename,[2179187813,...seeds],Math.min(24,os.availableParallelism()));
  const [regression,...groups] = results;
  const positions = groups.flatMap(g=>g.positions);
  const summary=[];
  for (const phase of ["final","trigger","preceding"]) for (const name of Object.keys(policies)) {
    const rows = positions.filter(p=>p.phase===phase);
    const winnable = rows.filter(p=>p.winner===p.seat);
    summary.push({phase,name,roots:rows.length,oracleUnknown:rows.filter(p=>p.winner===null).length,
      winnable:winnable.length,held:winnable.filter(p=>p[name].winner===p.seat).length,
      lost:winnable.filter(p=>p[name].winner===1-p.seat).length,
      unresolved:winnable.filter(p=>p[name].winner===null).length,
      laterMistake:winnable.filter(p=>p[name].firstMoveWinner===p.seat && p[name].winner===1-p.seat).length});
  }
  const file=path.join(__dirname,"l6-best-response.json");
  fs.writeFileSync(file+"."+process.pid,JSON.stringify({seeds,studentModelHash:training.modelHash,summary,regression,groups})+"\n");
  fs.renameSync(file+"."+process.pid,file);
  console.table(summary);
}
if (require.main===module) {
  if (isMainThread) main().catch(error=>{console.error(error);process.exitCode=1;});
  else parentPort.postMessage(workerData.map(auditSeed));
}
