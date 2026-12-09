const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const {isMainThread,parentPort,workerData} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const {runSeedShards} = require("./seed-workers.cjs");
const {randomSource} = require("./random-legal.cjs");
const {fitAdvantage} = require("./paired-regression.cjs");
const base = require("./p5-own/l4.json");
const own = sim.createOwnValueScorer(base);
const opponent = sim.createValueScorer(require("./p4-paired/l3.json"),2);
const dir = path.join(__dirname,"p5-own-paired");
const splits = require("./p5-own-paired/seeds.json");
const digest = value => createHash("sha256").update(JSON.stringify(value)).digest("hex");

async function collectGame(seed,n,seat) {
  const game = sim.createSimulation(n,seed);
  const levels = Array(n).fill(2);
  levels[seat] = 3;
  const random = randomSource(seed+n);
  const roots = [];
  const limit = n===2 ? 5 : 8;
  let seen = 0;
  const check = (_,result) => assert.equal(result.reason,"scored");
  const reference = await sim.runSimulation(game,{levels,maxActions:600,onDecision:check,scorer(input) {
    if (input.difficulty===2) return opponent(input);
    const {scores,options} = sim.ownFinalists(input,base);
    const first = options[0];
    const alternatives = options.slice(1).filter(o => o.x.some((v,i) => v!==first.x[i]));
    if (alternatives.length) {
      seen++;
      const slot = seen<=limit ? seen-1 : Math.floor(random()*seen);
      if (slot<limit) {
        const other = alternatives[Math.floor(random()*alternatives.length)];
        const x = other.x.map((v,i) => i===0 ? 1 : v-first.x[i]);
        assert.ok(x.every(Number.isFinite));
        roots[slot] = {board:structuredClone(game),step:game.history.length,baseId:first.id,otherId:other.id,x};
      }
    }
    return scores;
  }});
  assert.equal(reference.reason,"terminal");
  const records = [];
  for (const {board,step,baseId,otherId,x} of roots) {
    assert.equal(game.history[step].id,baseId);
    assert.equal(board.currentPlayerIndex,seat);
    sim.applyGameAction(board,otherId);
    const branch = await sim.runSimulation(board,{levels,maxActions:600-step-1,onDecision:check,
      scorer:input => input.difficulty===3 ? own(input) : opponent(input)});
    assert.equal(branch.reason,"terminal");
    records.push({seed,n,seat,step,baseId,otherId,x,baseWinner:reference.winner,otherWinner:branch.winner});
  }
  return records;
}

function fitPairs(records) {
  const model = {version:1,difficulty:3,features:sim.ownPairFeatures,weights:{},mix:{}};
  const stats = {};
  for (const n of [2,3,4]) {
    const rows = records.filter(r => r.n===n);
    const differences = rows.flatMap(r => {
      const fullWin = Number(r.seat===r.otherWinner), blindWin = Number(r.seat===r.baseWinner);
      return [{x:r.x,fullWin,blindWin},{x:r.x.map((v,i) => i===0 ? 1 : -v),fullWin:blindWin,blindWin:fullWin}];
    });
    model.weights[n] = fitAdvantage(differences);
    model.weights[n][0] = 0;
    model.mix[n] = 1;
    stats[n] = {pairs:rows.length,gained:rows.filter(r => r.otherWinner===r.seat && r.baseWinner!==r.seat).length,
      lost:rows.filter(r => r.otherWinner!==r.seat && r.baseWinner===r.seat).length};
  }
  return {model,stats};
}

async function main() {
  const all = [...Object.values(splits).flat(),...Object.values(require("./p5-own/seeds.json")).flat(),
    ...require("../audit/p5-adjacent-seeds.json"),...require("../audit/p5-own-fresh-seeds.json")];
  assert.ok(all.every(s => Number.isInteger(s) && s>=1_000_000 && s<2**32));
  assert.equal(new Set(all).size,all.length);
  assert.equal(digest(base),require("./p5-own/calibration.json").modelHash);
  const groups = await runSeedShards(__filename,splits.train.map((seed,i) => ({seed,i})));
  const records = groups.flat();
  const {model,stats} = fitPairs(records);
  const data = records.map(r => JSON.stringify(r)).join("\n")+"\n";
  fs.writeFileSync(path.join(dir,"pairs.jsonl"),data);
  fs.writeFileSync(path.join(dir,"regression.json"),JSON.stringify(model,null,2)+"\n");
  fs.writeFileSync(path.join(dir,"fit.json"),JSON.stringify({referenceGames:groups.length*3,
    pairHash:createHash("sha256").update(data).digest("hex"),baseHash:digest(base),stats},null,2)+"\n");
  console.log(stats);
}
if (require.main===module && !isMainThread) {
  (async () => {
    const groups = [];
    for (const {seed,i} of workerData) {
      const records = [];
      for (const n of [2,3,4]) records.push(...await collectGame(seed,n,i%n));
      groups.push(records);
    }
    parentPort.postMessage(groups);
  })().catch(error => {throw error;});
} else if (require.main===module) main().catch(error => {console.error(error);process.exitCode=1;});
module.exports = {fitPairs,collectGame};
