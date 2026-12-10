const {isMainThread,parentPort}=require("node:worker_threads");
const {inspect}=require("./inspect.cjs");
if (!isMainThread && require.main===module) parentPort.on("message",task=>{
  try {
    const row=inspect(task,()=>parentPort.postMessage({count:0}));
    parentPort.postMessage({count:1});
    parentPort.postMessage({row});
  }
  catch(e) {parentPort.postMessage({error:e.stack});}
});
