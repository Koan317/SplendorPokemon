const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const assert = require("node:assert/strict");
const {isMainThread,parentPort,workerData} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const {solveEndgame} = require("../training/l6-endgame.cjs");
const {createTeacher} = require("../training/l6-search.cjs");
const {createEndgameStudent} = require("../training/l6-endgame-policy.cjs");
const {runSeedShards} = require("../training/seed-workers.cjs");
const {freshSeeds} = require("./l6-pruning-pairs.cjs");
const previous = require("./l6-best-response.json");
const training = require("../training/l6-endgame-student/report.json");
const policies = {oracle:undefined,fixed:createTeacher(require("../training/l6-local/model.json"),4),
  student:createEndgameStudent(require("../training/l6-endgame-student/model.json"))};
const budget = {nodes:12000,depth:24,entryPlies:3};

function check(game,extraRound) {
  const out = {};
  for (const [name,policy] of Object.entries(policies)) {
    const proof=solveEndgame(game,{...budget,extraRound,rootPolicy:policy});
    const sample=proof.actions.find(a=>a.winner===proof.winner);
    if (proof.winner!==null) {
      const leaf=structuredClone(game);
      for (const id of sample.line) {
        if (policy && leaf.currentPlayerIndex===proof.seat) assert.equal(policy(leaf),id);
        sim.applyGameAction(leaf,id);
      }
      assert.ok(leaf.victoryResolved);
      assert.equal(sim.rankPlayers(leaf)[0].index,proof.winner);
    }
    out[name]={winner:proof.winner,visited:proof.visited,cutoffs:proof.cutoffs,
      line:proof.winner===null ? null : sample.line};
  }
  return out;
}

function inspect(seed) {
  const game=sim.createSimulation(2,seed);
  while (!game.endTriggered && !game.victoryResolved && game.history.length<600) {
    sim.applyGameAction(game,policies.fixed(game));
  }
  assert.ok(game.endTriggered);
  const triggerSeat=game.history.at(-1).seat;
  const replay=sim.createSimulation(2,seed);
  const starts=new Map();
  let anchor;
  for (const event of game.history.slice(0,-1)) {
    if (event.seat!==triggerSeat && !replay.perTurn.primaryAction) {
      if (!starts.has(replay.turn)) starts.set(replay.turn,structuredClone(replay));
      if (sim.enumerateActions(replay).length>1) anchor=structuredClone(replay);
    }
    sim.applyGameAction(replay,event.id);
  }
  assert.ok(anchor && starts.has(anchor.turn-1));
  const old=previous.groups.find(g=>g.seed===seed)?.positions.find(p=>p.phase==="preceding");
  if (old) assert.equal(anchor.history.length,old.step);
  const positions=[];
  for (const [phase,board] of [["anchor",anchor],["earlier",starts.get(anchor.turn-1)]]) {
    const short=check(board,false), extended=check(board,true);
    for (const name of Object.keys(policies)) {
      const a=short[name].winner,b=extended[name].winner;
      if (a!==null && b!==null) assert.equal(a,b);
    }
    if (old && phase==="anchor") assert.equal(short.oracle.winner,old.winner);
    positions.push({phase,turn:board.turn,seat:board.currentPlayerIndex,step:board.history.length,short,extended});
  }
  return {seed,moves:game.history.map(e=>e.id),positions};
}

function summarize(groups,phase) {
  const rows=groups.map(g=>g.positions.find(p=>p.phase===phase));
  const out={positions:rows.length,shortSolved:0,extendedSolved:0,retainedOnly:0,newProofs:0,unknown:0,
    winnable:0,fixed:{held:0,lost:0,unknown:0},student:{held:0,lost:0,unknown:0}};
  for (const p of rows) {
    const a=p.short.oracle.winner,b=p.extended.oracle.winner;
    out.shortSolved+=Number(a!==null);
    out.extendedSolved+=Number(b!==null);
    out.newProofs+=Number(a===null && b!==null);
    out.retainedOnly+=Number(a!==null && b===null);
    const winner=b ?? a;
    out.unknown+=Number(winner===null);
    if (winner!==p.seat) continue;
    out.winnable++;
    for (const name of ["fixed","student"]) {
      const value=p.extended[name].winner ?? p.short[name].winner;
      out[name][value===null ? "unknown" : value===p.seat ? "held" : "lost"]++;
    }
  }
  return out;
}

async function main() {
  const repeat=previous.seeds.slice(0,24);
  const fresh=freshSeeds(1260911,24,[...previous.seeds,...training.priorTrainingSeeds,...Object.values(training.splits).flat(),
    ...require("./l6-opening-matches.json").groups.map(g=>g.seed),...require("./l6-lower-ranks.json").seeds,
    ...require("./l6-third-matches.json").groups.map(g=>g.seed),...require("./l6-pruning-pairs.json").ordinarySeeds]);
  const groups=await runSeedShards(__filename,[...repeat,...fresh],Math.min(24,os.availableParallelism()));
  const summary={};
  for (const [name,seeds] of [["repeat",repeat],["fresh",fresh]]) {
    const rows=groups.filter(g=>seeds.includes(g.seed));
    summary[name]=Object.fromEntries(["anchor","earlier"].map(phase=>[phase,summarize(rows,phase)]));
  }
  const file=path.join(__dirname,"l6-extra-round.json");
  fs.writeFileSync(file+"."+process.pid,JSON.stringify({budget,repeat,fresh,summary,groups})+"\n");
  fs.renameSync(file+"."+process.pid,file);
  console.log(JSON.stringify(summary));
}
if (require.main===module) {
  if (isMainThread) main().catch(error=>{console.error(error);process.exitCode=1;});
  else parentPort.postMessage(workerData.map(inspect));
}
