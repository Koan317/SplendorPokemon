const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const {createHash} = require("node:crypto");
const sim = require("../game.simulation.cjs");
const {randomSource} = require("../training/random-legal.cjs");
const l3 = require("../training/p4-paired/l3.json");
const l4 = require("../training/p5-threat/l4.json");
const base = sim.createValueScorer(l3,2);
const digest = value => createHash("sha256").update(JSON.stringify(value)).digest("hex");

async function play(seed,players,seat,enabled,timings,model) {
  const game = sim.createSimulation(players,seed);
  const levels = Array(players).fill(2);
  if (enabled) levels[seat] = 3;
  let first = null, changes = 0, evaluatedTies = 0;
  const create = model.version === 2 ? sim.createEvidenceScorer : sim.createInterferenceScorer;
  const policy = create(model,base,event => {
    evaluatedTies++;
    if (event.selectedId === event.baseId) return;
    changes++;
    first ??= {step:game.history.length,...event};
  });
  const result = await sim.runSimulation(game,{levels,maxActions:600,scorer(input) {
    if (input.difficulty === 2) return base(input);
    const start = performance.now();
    const scores = policy(input);
    timings.push(performance.now()-start);
    return scores;
  },onDecision(input,decision) {
    if (decision.reason !== "scored") throw Error("Unexpected fallback");
  }});
  return {winner:result.winner ?? null,actions:game.history.map(e => e.id),first,changes,evaluatedTies};
}

function summarize(groups,field) {
  const values = groups.map(group => group.reduce((s,r) => s+r[field]/(3*r.players),0));
  const random = randomSource(317);
  const boot = [];
  for (let b=0;b<5000;b++) {
    let total = 0;
    for (let j=0;j<values.length;j++) total += values[Math.floor(random()*values.length)];
    boot.push(total/values.length);
  }
  boot.sort((a,b) => a-b);
  return {mean:values.reduce((a,b) => a+b,0)/values.length,ci95:[boot[124],boot[4874]]};
}

async function evaluate(firstSeed,count,model = l4) {
  const groups = [], timings = [];
  for (let seed=firstSeed;seed<firstSeed+count;seed++) {
    const group = [];
    for (const players of [2,3,4]) {
      // Disabling interference makes every seat L3, so all rotations share this exact control.
      const off = await play(seed,players,0,false,timings,model);
      for (let seat=0;seat<players;seat++) {
        const on = await play(seed,players,seat,true,timings,model);
        const target = on.first?.target;
        const divergence = on.actions.findIndex((id,i) => id !== off.actions[i]);
        if (divergence !== (on.first?.step ?? -1) ||
            (on.first && (on.first.selectedId !== on.actions[divergence] || on.first.baseId !== off.actions[divergence]))) {
          throw Error("First changed action did not match paired trajectories");
        }
        group.push({seed,players,seat,offWinner:off.winner,onWinner:on.winner,offActions:off.actions.length,onActions:on.actions.length,
          ownDelta:Number(on.winner === seat)-Number(off.winner === seat),
          targetDelta:target === undefined ? 0 : Number(on.winner === target)-Number(off.winner === target),
          first:on.first,changes:on.changes,evaluatedTies:on.evaluatedTies});
      }
    }
    groups.push(group);
  }
  timings.sort((a,b) => a-b);
  const pairs = groups.flat();
  return {firstSeed,count,minimumGain:model.minimumGain ?? 0,modelHashes:[digest(l3),digest(model)],node:process.version,cpu:os.cpus()[0].model,
    pairs,summary:{pairs:pairs.length,uniqueGames:count*12,completed:pairs.every(r => r.onWinner !== null && r.offWinner !== null),
      changedPairs:pairs.filter(r => r.first).length,changes:pairs.reduce((s,r) => s+r.changes,0),
      ownDelta:summarize(groups,"ownDelta"),targetDelta:summarize(groups,"targetDelta"),
      decisions:timings.length,p95Ms:timings[Math.ceil(timings.length*0.95)-1]}};
}

async function main() {
  const guarded = process.argv.includes("--guarded");
  const paired = process.argv.includes("--paired");
  const report = paired ? await evaluate(52200,24,require("../training/p5-intervention/l4.json")) :
    guarded ? await evaluate(52100,24,{...l4,minimumGain:0.005}) : await evaluate(52000,8);
  const file = paired ? "p5-paired-development.json" : guarded ? "p5-guarded-development.json" : "p5-development.json";
  fs.writeFileSync(path.join(__dirname,file),JSON.stringify(report)+"\n");
  console.log(JSON.stringify(report.summary));
  if (!report.summary.completed) process.exitCode = 1;
}
module.exports = {evaluate};
if (require.main === module) main().catch(error => {console.error(error);process.exitCode=1;});
