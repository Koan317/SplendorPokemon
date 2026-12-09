const os = require("node:os");
const {Worker} = require("node:worker_threads");

// Each worker returns one item per input, preserving ordered, whole-seed splits.
async function runSeedShards(file,items,workers = Math.min(8,os.availableParallelism())) {
  if (!Number.isSafeInteger(workers) || workers < 1) throw new RangeError("Expected a positive worker count");
  const chunk = Math.max(1,Math.ceil(items.length/workers));
  const jobs = [];
  for (let i=0;i<items.length;i+=chunk) {
    const shard = items.slice(i,i+chunk);
    jobs.push(new Promise((resolve,reject) => {
      const worker = new Worker(file,{workerData:shard});
      let groups;
      worker.on("message",result => { groups=result; });
      worker.on("error",reject);
      worker.on("exit",code => {
        if (code === 0 && groups?.length === shard.length) resolve(groups);
        else reject(Error("Incomplete seed worker: "+code));
      });
    }));
  }
  return (await Promise.all(jobs)).flat();
}
module.exports = {runSeedShards};
