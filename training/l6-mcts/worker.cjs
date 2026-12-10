const {parentPort,isMainThread}=require("node:worker_threads");
const {play}=require("./game.cjs");
if(!isMainThread && require.main===module) parentPort.on("message",task=>{
  try { parentPort.postMessage({row:play(task,count=>parentPort.postMessage({count}))}); }
  catch(error) { parentPort.postMessage({error:error.stack}); }
});
