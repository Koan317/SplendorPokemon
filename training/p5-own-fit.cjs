const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const {isMainThread,workerData,parentPort} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const {fit,metrics} = require("./p4-fit.cjs");
const {randomSource} = require("./random-legal.cjs");
const {runSeedShards} = require("./seed-workers.cjs");
const splits = require("./p5-own/seeds.json");
const l3 = sim.createValueScorer(require("./p4-paired/l3.json"),2);
const digest = value => createHash("sha256").update(JSON.stringify(value)).digest("hex");
// Exploration policy only. The fitted weights come from terminal win labels.
const explorer = [0,0,0,18,6,6,1.5,2,1.8,-1.5,2,1.4,0.5,1.4,2,0.2,-0.5];

async function collect(seed,index) {
  const games = [];
  for (const n of [2,3,4]) {
    const game = sim.createSimulation(n,seed);
    const seat = index%n;
    const levels = Array(n).fill(2);
    levels[seat] = 3;
    const random = randomSource(seed+n);
    const rows = [];
    const result = await sim.runSimulation(game,{levels,maxActions:600,scorer(input) {
      if (input.difficulty === 2) return l3(input);
      const actions = sim.ownActionRows(input);
      const scores = random()<0.45 ? l3({...input,difficulty:2}) :
        actions.map(row => ({id:row.id,value:row.terminalWin ?? sim.valueProbability(explorer,row.x)}));
      const order = scores.map((s,i) => ({...s,i})).sort((a,b) => b.value-a.value);
      const choice = random()<0.2 ? order[Math.floor(random()*Math.min(4,order.length))] : order[0];
      if (actions.length>1 && actions[choice.i].terminalWin === null) {
        rows.push({step:game.history.length,id:choice.id,x:actions[choice.i].x});
      }
      return actions.map(row => ({id:row.id,value:Number(row.id===choice.id)}));
    },onDecision(input,r) {assert.equal(r.reason,"scored");}});
    assert.equal(result.reason,"terminal");
    games.push({n,seat,winner:result.winner,steps:game.history.length,rows});
  }
  return {seed,games};
}

async function main() {
  const allSeeds = [...Object.values(splits).flat(),...require("../audit/p5-adjacent-seeds.json")];
  assert.ok(allSeeds.every(seed => Number.isInteger(seed) && seed>=1_000_000 && seed<2**32));
  assert.equal(new Set(allSeeds).size,allSeeds.length);
  const data = {};
  const manifest = {};
  for (const split of ["train","validation"]) {
    const groups = await runSeedShards(__filename,splits[split].map((seed,index) => ({seed,index})));
    data[split] = {2:[],3:[],4:[]};
    for (const {games} of groups) for (const {n,seat,winner,rows} of games) {
      for (const {x} of rows) {
        assert.ok(x.length===sim.ownFeatures.length && x.every(Number.isFinite));
        data[split][n].push({x,label:Number(seat===winner),playerCount:n});
      }
    }
    manifest[split] = {decks:groups.length,games:groups.length*3,rowsHash:digest(groups)};
  }
  const model = {version:1,difficulty:3,features:sim.ownFeatures,weights:{}};
  const statistics = {};
  for (const n of [2,3,4]) {
    const fitted = fit(data.train[n],data.validation[n],3,sim.ownFeatures);
    model.weights[n] = fitted.model.weights;
    statistics[n] = {equalChance:metrics(null,data.validation[n]),...fitted.report};
  }
  const dir = path.join(__dirname,"p5-own");
  fs.writeFileSync(path.join(dir,"supervised.json"),JSON.stringify(model,null,2)+"\n");
  fs.writeFileSync(path.join(dir,"fit.json"),JSON.stringify({manifest,statistics,modelHash:digest(model)},null,2)+"\n");
  console.log(manifest);
}
if (require.main === module && !isMainThread) {
  (async () => {
    const groups = [];
    for (const {seed,index} of workerData) groups.push(await collect(seed,index));
    parentPort.postMessage(groups);
  })().catch(error => {throw error;});
} else if (require.main === module) main().catch(error => {console.error(error);process.exitCode=1;});
module.exports = {explorer};
