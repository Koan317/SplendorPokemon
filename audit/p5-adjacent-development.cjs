const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const {Worker, isMainThread, workerData, parentPort} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const {inspectOpenings} = require("./p5-adjacent-openings.cjs");
const {interval} = require("./seed-interval.cjs");
const seeds = require("./p5-adjacent-seeds.json");
const weights = [1,2].map(level => require("../"+sim.publishedModelPaths[level]));
weights.push(require("../training/p5-outlook/l4.json"));
const scorers = weights.slice(0,2).map((w,i) => sim.createValueScorer(w,i+1));
scorers.push(sim.createEvidenceScorer(weights[2],scorers[1]));
const hash = text => createHash("sha256").update(text).digest("hex");
const maxActions = 600;

async function playSeed(seed) {
  const games = [];
  for (const players of [2,3,4]) {
    for (const high of [2,3,4]) {
      for (let seat=0; seat<players; seat++) {
        const game = sim.createSimulation(players, seed);
        const levels = Array(players).fill(high-2);
        levels[seat] = high-1;
        const result = await sim.runSimulation(game,{levels, maxActions,
          scorer:input => scorers[input.difficulty-1](input),
          onDecision(input, decision) {
            if (input.difficulty === 0) {
              assert.equal(decision.reason,"first-legal");
              assert.notEqual(decision.ruleId,"L1.default");
            } else assert.equal(decision.reason,"scored");
          }});
        assert.equal(result.reason,"terminal");
        assert.ok(Number.isInteger(result.winner) && result.winner >= 0 && result.winner < players);
        games.push({players,high,seat,winner:result.winner,actions:game.history.length});
      }
    }
  }
  return {seed,games};
}

function summarize(groups) {
  const bySize = [];
  for (const players of [2,3,4]) {
    const rates = [];
    const pairs = [];
    const gaps = [];
    for (const high of [2,3,4]) {
      const bySeed = groups.map(group => {
        const games = group.games.filter(g => g.players === players && g.high === high);
        assert.deepEqual(games.map(g => g.seat),Array.from({length:players},(_,i) => i));
        return games.filter(g => g.seat === g.winner).length/players;
      });
      const wins = bySeed.reduce((sum,rate) => sum+Math.round(rate*players),0);
      const games = groups.length*players;
      pairs.push({high,wins,games,rate:wins/games,ci95:interval(bySeed)});
      if (rates.length) {
        const previous = rates[rates.length-1];
        const delta = bySeed.map((r,i) => r-previous[i]);
        gaps.push({high,mean:delta.reduce((a,b) => a+b,0)/delta.length,ci95:interval(delta)});
      }
      rates.push(bySeed);
    }
    bySize.push({players,pairs,gaps});
  }
  return bySize;
}

function runShard(shard) {
  return new Promise((resolve,reject) => {
    const worker = new Worker(__filename,{workerData:shard});
    let groups;
    worker.on("message",result => { groups = result; });
    worker.on("error",reject);
    worker.on("exit",code => {
      if (code === 0 && groups?.length === shard.length) resolve(groups);
      else reject(Error("Incomplete adjacent match worker: "+code));
    });
  });
}

async function main() {
  const coverage = inspectOpenings();
  const hashes = weights.map(w => hash(JSON.stringify(w)));
  assert.deepEqual(hashes.slice(0,2),require("./p4-paired-acceptance.json").modelHashes);
  assert.deepEqual(hashes.slice(1),require("./p5-outlook-development.json").modelHashes);
  const ruleHash = hash(fs.readFileSync(path.join(__dirname,"../game.l1.js"),"utf8").replace(/\r\n/g,"\n"));
  assert.equal(ruleHash,"8f4f5323fd90eb21bd819817eab5333884e9e2abfec2d9648fe6e0efd0af95af");
  const workers = Math.min(8,os.availableParallelism());
  const chunk = Math.ceil(seeds.length/workers);
  const jobs = [];
  for (let i=0;i<seeds.length;i+=chunk) jobs.push(runShard(seeds.slice(i,i+chunk)));
  const groups = (await Promise.all(jobs)).flat();
  assert.deepEqual(groups.map(g => g.seed),seeds);
  const summary = summarize(groups);
  const report = {split:"development",maxActions,node:process.version,ruleHash,modelHashes:hashes,
    coverage,summary,groups};
  fs.writeFileSync(path.join(__dirname,"p5-adjacent-development.json"),JSON.stringify(report)+"\n");
  console.log(JSON.stringify(summary));
}

if (!isMainThread) {
  (async () => {
    const groups = [];
    for (const seed of workerData) groups.push(await playSeed(seed));
    parentPort.postMessage(groups);
  })().catch(error => {throw error;});
} else if (require.main === module) main().catch(error => {console.error(error);process.exitCode=1;});
module.exports = {playSeed,summarize};
