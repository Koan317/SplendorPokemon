const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const {isMainThread,parentPort,workerData} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const model = require("../training/l6-local/model.json");
const {rankedActions,startBranch,advanceBranch,createTeacher} = require("../training/l6-search.cjs");
const {createAdaptiveTeacher,limits} = require("../training/l6-adaptive.cjs");
const {baseline} = require("../training/l6-pilot.cjs");
const {runSeedShards} = require("../training/seed-workers.cjs");
const {freshSeeds,finish} = require("./l6-pruning-pairs.cjs");
const {interval} = require("./seed-interval.cjs");
const previous = require("./l6-pruning-pairs.json");
const fixed = createTeacher(model,4);
const policies = {fixed,adaptive:createAdaptiveTeacher(model)};

function inspect(job) {
  const {seat,seed,source} = job;
  const game = sim.createSimulation(2,seed);
  while (!game.victoryResolved && game.history.length < 600) {
    if (source === "fresh" ? game.turn === job.round && game.currentPlayerIndex === seat :
        game.history.length === job.step) break;
    sim.applyGameAction(game,game.currentPlayerIndex === seat ? fixed(game) : baseline(game));
  }
  assert.equal(game.currentPlayerIndex,seat);
  assert.ok(!game.victoryResolved && game.history.length < 600);
  let width = 0;
  const adaptiveId = createAdaptiveTeacher(model,t=>{width=t.width;})(game);
  if (source !== "fresh") {
    assert.equal(fixed(game),job.fixedId);
    assert.equal(adaptiveId,job.adaptiveId);
  }
  const root = {source,seed,seat,turn:game.turn,step:game.history.length,width};
  if (width !== 6) return {...root,reason:"width"};
  const lines = rankedActions(game).slice(0,6).map(id =>
    advanceBranch(startBranch(game,id),limits.probe,seat,model.weights)).sort((a,b)=>b.value-a.value);
  const options = lines.map(line => {
    const shallow = line.value, start = line.depth;
    let reply = null;
    while (!line.branch.victoryResolved && !reply && line.depth < start+4) {
      advanceBranch(line,line.depth+1,seat,model.weights);
      const event = line.branch.history.at(-1);
      if (event.seat !== seat && !["end","return"].includes(event.type)) reply = event.id;
    }
    const winners = {};
    for (const [name,policy] of Object.entries(policies)) winners[name] = finish(game,line.id,seat,policy);
    return {id:line.id,shallow,after:line.value,depth:line.depth,reply,terminal:line.branch.victoryResolved,winners};
  });
  return {...root,options};
}

function measure(rows,policy,lowerOnly) {
  let eligible=0, changed=0, rescues=0, reversals=0, latePicks=0, incomplete=0;
  let informativePairs=0, beforeCredit=0, afterCredit=0;
  const seedDeltas = new Map();
  for (const row of rows) {
    if (!seedDeltas.has(row.seed)) seedDeltas.set(row.seed,[]);
    let gain = 0;
    if (row.options) {
      eligible++;
      const available = lowerOnly ? row.options.slice(3) : row.options;
      const complete = available.every(o=>o.reply || o.terminal);
      if (!complete) incomplete++;
      const after = complete ? [...available].sort((a,b)=>b.after-a.after)[0] : available[0];
      changed += Number(after.id !== available[0].id);
      latePicks += Number(row.options.indexOf(after)>=3);
      gain = Number(after.winners[policy]===row.seat)-Number(available[0].winners[policy]===row.seat);
      rescues += Number(gain>0); reversals += Number(gain<0);
      for (const win of available.filter(o=>o.winners[policy]===row.seat)) {
        for (const loss of available.filter(o=>o.winners[policy]!==row.seat)) {
          informativePairs++;
          const credit = (a,b) => (Math.sign(a-b)+1)/2;
          beforeCredit += credit(win.shallow,loss.shallow);
          afterCredit += complete ? credit(win.after,loss.after) : credit(win.shallow,loss.shallow);
        }
      }
    }
    seedDeltas.get(row.seed).push(gain);
  }
  const means = [...seedDeltas.values()].map(ds=>ds.reduce((a,b)=>a+b,0)/ds.length);
  return {eligible,incomplete,changed,latePicks,rescues,reversals,informativePairs,beforeCredit,afterCredit,
    gainCI95:interval(means)};
}

async function main() {
  const jobs = previous.rows.filter(r=>r.finals).map(({source,seed,seat,step,fixedId,adaptiveId}) =>
    ({source,seed,seat,step,fixedId,adaptiveId}));
  const exclude = [...previous.ordinarySeeds,...require("./l6-third-matches.json").groups.map(g=>g.seed)];
  const seeds = freshSeeds(1260905,48,exclude);
  for (const [i,seed] of seeds.entries()) for (const seat of [0,1]) {
    jobs.push({source:"fresh",seed,seat,round:1+(i+seat*3)%6});
  }
  const rows = await runSeedShards(__filename,jobs,Math.min(24,os.availableParallelism()));
  const summary = [];
  for (const source of ["historical","ordinary","fresh"]) for (const lowerOnly of [true,false]) {
    for (const policy of Object.keys(policies)) {
      summary.push({source,lowerOnly,policy,...measure(rows.filter(r=>r.source===source),policy,lowerOnly)});
    }
  }
  const modelHash = createHash("sha256").update(JSON.stringify(model)).digest("hex");
  const file = path.join(__dirname,"l6-lower-ranks.json");
  fs.writeFileSync(file+"."+process.pid,JSON.stringify({modelHash,seeds,summary,rows})+"\n");
  fs.renameSync(file+"."+process.pid,file);
  console.table(summary.filter(r=>r.source==="fresh"));
}
if (require.main === module) {
  if (isMainThread) main().catch(error=>{console.error(error);process.exitCode=1;});
  else parentPort.postMessage(workerData.map(inspect));
}
module.exports = {measure};
