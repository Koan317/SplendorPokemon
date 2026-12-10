const {isMainThread,parentPort}=require("node:worker_threads");
const {fitGrid}=require("./fit.cjs");
const {development,fresh,latency}=require("./evaluate.cjs");
async function evaluate(task,progress) {
  switch (task.job.split) {
    case "fit": return fitGrid(task.job,task.train,task.tune,task.fitting);
    case "development": return development(task);
    case "fresh": return fresh(task,progress);
    case "latency": return latency(task,progress);
    default: throw Error("Unknown stage "+task.job.split);
  }
}
if (!isMainThread && require.main===module) parentPort.on("message",async task=>{
  try {parentPort.postMessage({row:await evaluate(task,count=>parentPort.postMessage({count}))});}
  catch(e) {parentPort.postMessage({error:e.stack});}
});
module.exports={evaluate};
