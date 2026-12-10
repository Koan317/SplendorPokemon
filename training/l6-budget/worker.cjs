const {parentPort,isMainThread}=require("node:worker_threads");
const {matches,timing}=require("./games.cjs");
if(!isMainThread && require.main===module) parentPort.on("message",task=>{
  try {
    const row=task.job.split==="matches"?matches(task,n=>parentPort.postMessage({count:n})):timing(task);
    parentPort.postMessage({row});
  } catch(e) {parentPort.postMessage({error:e.stack});}
});
