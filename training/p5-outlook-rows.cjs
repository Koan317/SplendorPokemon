const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const {Worker,isMainThread,parentPort,workerData} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const base = sim.createValueScorer(require("./p4-paired/l3.json"),2);

async function extend(groups) {
  const rows = [];
  for (const roots of groups) {
    const {seed,n} = roots[0];
    const byStep = new Map(roots.map(r => [r.step,r]));
    const game = sim.createSimulation(n,seed);
    let proposal;
    const propose = sim.createInterferenceScorer(require("./p5-threat/l4.json"),base,e => {proposal=e;});
    const result = await sim.runSimulation(game,{levels:Array(n).fill(2),maxActions:600,scorer(input) {
      const r = byStep.get(game.history.length);
      if (r) {
        const view = sim.prepareDecision(game,3).input;
        proposal = null;
        propose(view);
        assert.ok(proposal && proposal.baseId === r.baseId && proposal.selectedId === r.alternativeId && proposal.target === r.target);
        const x = Array.from(sim.interventionOutlook(view,proposal,base));
        assert.deepEqual(x.slice(0,r.x.length),r.x);
        rows.push({...r,x});
        byStep.delete(r.step);
      }
      return base(input);
    }});
    assert.ok(!byStep.size && result.reason === "terminal" && roots.every(r => r.controlWinner === result.winner));
  }
  return rows;
}

async function main() {
  const dir = path.join(__dirname,"p5-outlook");
  fs.mkdirSync(dir,{recursive:true});
  for (const [split,file] of [["train","p5-intervention/pairs.jsonl"],["calibration","../audit/p5-replay-development.jsonl"]]) {
    const byGame = new Map();
    const rows = fs.readFileSync(path.join(__dirname,file),"utf8").trim().split(/\r?\n/).map(JSON.parse);
    for (const row of rows) {
      const id = row.seed+"-"+row.n;
      if (!byGame.has(id)) byGame.set(id,[]);
      byGame.get(id).push(row);
    }
    const partitions = [[],[],[],[]];
    Array.from(byGame.values()).forEach((group,i) => partitions[i%4].push(group));
    const shards = await Promise.all(partitions.map(groups => new Promise((resolve,reject) => {
      const worker = new Worker(__filename,{workerData:groups});
      let output;
      worker.on("message",result => {output=result;});
      worker.on("error",reject);
      worker.on("exit",code => code === 0 && output ? resolve(output) : reject(Error("Replay failed: "+code)));
    })));
    const extended = shards.flat().sort((a,b) => a.seed-b.seed || a.n-b.n || a.step-b.step);
    fs.writeFileSync(path.join(dir,split+".jsonl"),extended.map(r => JSON.stringify(r)).join("\n")+"\n");
    console.log(split,extended.length);
  }
}
if (!isMainThread) extend(workerData).then(rows => parentPort.postMessage(rows));
else if (require.main === module) main().catch(error => {console.error(error);process.exitCode=1;});
