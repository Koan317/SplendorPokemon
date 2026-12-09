const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const {gzipSync,gunzipSync} = require("node:zlib");
const {createHash} = require("node:crypto");
const {isMainThread,parentPort,workerData} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const {runSeedShards} = require("./seed-workers.cjs");
const {randomSource} = require("./random-legal.cjs");
const base = require("./p5-own/l4.json");
const paired = require("./p5-own-paired/l4.json");
const opponent = require("./p4-paired/l3.json");
const incumbent = sim.createOwnPairScorer(paired,base);
const l3 = sim.createValueScorer(opponent,2);
const dir = path.join(__dirname,"p5-capacity");
const seeds = require("./p5-capacity/seeds.json");
const hash = value => createHash("sha256").update(JSON.stringify(value)).digest("hex");
const pick = (items,random) => items[Math.floor(random()*items.length)];

function chooseOutside(options,random) {
  const bands = [options.filter(o => o.rank<=6),options.filter(o => o.rank>6)].filter(b => b.length);
  if (!bands.length) return null;
  const byType = new Map();
  for (const o of pick(bands,random)) {
    const type = o.id.split(":")[0];
    if (!byType.has(type)) byType.set(type,[]);
    byType.get(type).push(o);
  }
  return pick(pick([...byType.values()],random),random);
}

async function collectGame(seed,n,seat) {
  const game = sim.createSimulation(n,seed);
  const levels = Array(n).fill(2);
  levels[seat]=3;
  const random = randomSource(seed+n);
  const stages = new Map();
  const check = (_,result) => assert.equal(result.reason,"scored");
  const continuation = input => input.difficulty===3 ? incumbent(input) : l3(input);
  const reference = await sim.runSimulation(game,{levels,maxActions:600,onDecision:check,scorer(input) {
    if (input.difficulty===3 && input.actions.length>=4) {
      const stage = game.turn<=3 ? "opening" : game.turn<=12 ? "middle" : "late";
      if (!stages.has(stage)) stages.set(stage,{seen:0,roots:[]});
      const stratum = stages.get(stage);
      stratum.seen++;
      const limit = n===2 ? 1 : 2;
      const slot = stratum.seen<=limit ? stratum.seen-1 : Math.floor(random()*stratum.seen);
      if (slot<limit) stratum.roots[slot]={board:structuredClone(game),step:game.history.length};
    }
    return continuation(input);
  }});
  assert.equal(reference.reason,"terminal");
  const records = [];
  for (const [stage,{roots}] of stages) for (const {board,step} of roots) {
    const input = sim.prepareDecision(board,3).input;
    const {options,anchor} = sim.capacityChoices(input,base,paired,Infinity);
    if (!anchor) continue;
    assert.equal(anchor.id,game.history[step].id);
    const inside = options.filter(o => o.rank<=3 && o!==anchor);
    const outside = chooseOutside(options.filter(o => o.rank>=4),random);
    for (const other of [inside.length ? pick(inside,random) : null,outside].filter(Boolean)) {
      const branch = structuredClone(board);
      sim.applyGameAction(branch,other.id);
      const result = await sim.runSimulation(branch,{levels,maxActions:600-step-1,onDecision:check,scorer:continuation});
      assert.equal(result.reason,"terminal");
      records.push({seed,n,seat,step,stage,rank:other.rank,baseId:anchor.id,otherId:other.id,
        first:anchor.x,other:other.x,baseWinner:reference.winner,otherWinner:result.winner});
    }
  }
  return records;
}

function readSplit(split) {
  const bytes = fs.readFileSync(path.join(dir,split+".jsonl.gz"));
  const data = gunzipSync(bytes);
  const manifest = JSON.parse(fs.readFileSync(path.join(dir,"manifest.json"),"utf8"));
  assert.equal(createHash("sha256").update(data).digest("hex"),manifest.splits[split].sha256);
  return data.toString("utf8").trim().split("\n").map(JSON.parse);
}
async function main() {
  const previous = require("./p5-own-paired/selection.json");
  assert.equal(hash(base),previous.baseHash);
  assert.equal(hash(paired),previous.modelHash);
  const all = [...Object.values(seeds).flat(),...Object.values(require("./p5-own/seeds.json")).flat(),
    ...Object.values(require("./p5-own-paired/seeds.json")).flat(),...require("../audit/p5-adjacent-seeds.json"),
    ...require("../audit/p5-own-fresh-seeds.json")];
  assert.ok(all.every(s => Number.isInteger(s) && s>=1_000_000 && s<2**32));
  assert.equal(new Set(all).size,all.length);
  const manifest = {base:hash(base),paired:hash(paired),opponent:hash(opponent),splits:{}};
  for (const split of ["train","validation","probe"]) {
    const groups = await runSeedShards(__filename,seeds[split].map((seed,i) => ({seed,i})));
    const rows = groups.flat();
    const data = rows.map(r => JSON.stringify(r)).join("\n")+"\n";
    fs.writeFileSync(path.join(dir,split+".jsonl.gz"),gzipSync(data));
    manifest.splits[split]={referenceGames:groups.length*3,pairs:rows.length,
      sha256:createHash("sha256").update(data).digest("hex")};
    console.log(split,manifest.splits[split]);
  }
  fs.writeFileSync(path.join(dir,"manifest.json"),JSON.stringify(manifest,null,2)+"\n");
}
if (require.main===module && !isMainThread) {
  (async () => {
    const groups=[];
    for (const {seed,i} of workerData) {
      const rows=[];
      for (const n of [2,3,4]) rows.push(...await collectGame(seed,n,i%n));
      groups.push(rows);
    }
    parentPort.postMessage(groups);
  })().catch(error => {throw error;});
} else if (require.main===module) main().catch(error => {console.error(error);process.exitCode=1;});
module.exports = {readSplit,collectGame,base,paired,incumbent,dir,seeds,hash};
