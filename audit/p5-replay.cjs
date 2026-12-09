const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const {Worker, isMainThread, parentPort, workerData} = require("node:worker_threads");
const {interventionPairs} = require("../training/p5-intervention-fit.cjs");

// Each worker owns whole deck seeds. Concatenate the shards in seed order.
async function replay(first,count) {
  const rows = [];
  for (let seed=first;seed<first+count;seed++) {
    for (const n of [2,3,4]) rows.push(...await interventionPairs(seed,n));
  }
  return rows;
}

function shard(first,count) {
  return new Promise((resolve,reject) => {
    const worker = new Worker(__filename,{workerData:{first,count}});
    let rows;
    worker.on("message",result => {rows=result;});
    worker.on("error",reject);
    worker.on("exit",code => code === 0 && rows ? resolve(rows) : reject(Error("Replay worker failed: "+code)));
  });
}

async function main() {
  const archive = fs.readFileSync(path.join(__dirname,"../training/p5-intervention/pairs.jsonl"),"utf8").trim().split("\n").map(JSON.parse);
  const [training,...development] = await Promise.all([shard(53000,8),
    ...Array.from({length:4},(_,i) => shard(55000+32*i,32))]);
  assert.deepEqual(training,archive.filter(r => r.seed<53008));
  const rows = development.flat();
  fs.writeFileSync(path.join(__dirname,"p5-replay-development.jsonl"),rows.map(r => JSON.stringify(r)).join("\n")+"\n");
  console.log(JSON.stringify({trainingReproduced:training.length,development:rows.length}));
}
if (!isMainThread) replay(workerData.first,workerData.count).then(rows => parentPort.postMessage(rows));
else if (require.main === module) main().catch(error => {console.error(error);process.exitCode=1;});
