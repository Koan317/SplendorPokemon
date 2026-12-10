const {Worker,isMainThread,parentPort} = require("node:worker_threads");
const {evaluate} = require("./position.cjs");

if (!isMainThread) parentPort.on("message",async job => {
  try {
    const row = await evaluate(job,count => parentPort.postMessage({count}));
    parentPort.postMessage({row});
  } catch (error) {
    parentPort.postMessage({error:error.stack});
  }
});

function dispatch(worker,job,onProgress) {
  return new Promise((resolve,reject) => {
    let timer;
    function finish(error,row) {
      clearTimeout(timer);
      worker.off("error",failed).off("exit",exited).off("message",message);
      if (error) reject(error);
      else resolve(row);
    }
    const failed = error => finish(error);
    const exited = code => finish(Error("Worker exited: "+code));
    function heartbeat() {
      clearTimeout(timer);
      timer = setTimeout(() => failed(Error("20 minutes without a completed world")),20*60_000);
    }
    function message(data) {
      if (data.error) return failed(Error(data.error));
      if (data.row) return finish(null,data.row);
      onProgress(data.count);
      heartbeat();
    }
    worker.once("error",failed).once("exit",exited).on("message",message);
    heartbeat();
    worker.postMessage(job);
  });
}

async function runJobs(jobs,workers,signal,{save,log,progress},workerFile = __filename) {
  let cursor=0, fatal;
  const active = new Set();
  const stop = () => {for (const worker of active) void worker.terminate();};
  signal.addEventListener("abort",stop,{once:true});
  async function slot() {
    let worker;
    async function close() {
      if (!worker) return;
      active.delete(worker);
      await worker.terminate();
      worker = undefined;
    }
    try {
      while (!signal.aborted && !fatal && cursor<jobs.length) {
        const job = jobs[cursor++];
        for (let attempt=1;attempt<=2;attempt++) {
          if (signal.aborted || fatal) return;
          if (!worker) {
            worker = new Worker(workerFile,{resourceLimits:{maxOldGenerationSizeMb:256}});
            active.add(worker);
          }
          try {
            const row = await dispatch(worker,job,progress);
            save(row,job);
            break;
          } catch (error) {
            await close();
            if (signal.aborted || fatal) return;
            log({event:"attempt-failed",job:job.index ?? job.job?.index,attempt,error:error.stack});
            if (attempt === 2) throw error;
          }
        }
      }
    } catch (error) {
      fatal ||= error;
      stop();
    } finally {await close();}
  }
  try {
    await Promise.all(Array.from({length:Math.min(workers,jobs.length)},slot));
    if (fatal) throw fatal;
  } finally {signal.removeEventListener("abort",stop);}
}
module.exports = {runJobs};
