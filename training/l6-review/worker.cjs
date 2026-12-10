const {parentPort,isMainThread}=require("node:worker_threads");
const {ledger}=require("./ledger.cjs");
const {replay}=require("./replay.cjs");
const {fixedReview}=require("./fixed.cjs");
async function evaluate(task,progress) {
  const {job}=task;
  if(job.split==="fixed") return fixedReview(job,progress);
  if(job.split==="cases") return replay(job,task.record);
  if(task.fixture) {
    const previous={...job,index:0,k:1,rules:["full"],worlds:2,checkWorlds:1};
    task.oracle=await require("../l4-oracle/position.cjs").evaluate(previous);
    task.record=await require("../l6-diagnostic/position.cjs").evaluate({job:previous,prior:task.oracle});
  }
  return ledger(task);
}
if(!isMainThread&&require.main===module) parentPort.on("message",async task=>{
  try {parentPort.postMessage({row:await evaluate(task,count=>parentPort.postMessage({count}))});}
  catch(e) {parentPort.postMessage({error:e.stack});}
});
module.exports={evaluate};
