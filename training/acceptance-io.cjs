// Shared by the offline acceptance runners. No search policy or training dependency.
const fs = require("node:fs");
const path = require("node:path");
const net = require("node:net");
const os = require("node:os");
const {createHash} = require("node:crypto");
const {Worker} = require("node:worker_threads");
const root = path.resolve(__dirname,"..");
const hash = data => createHash("sha256").update(data).digest("hex");

function options(args) {
  const {parseArgs} = require("node:util");
  const {values} = parseArgs({args,options:{smoke:{type:"boolean"},help:{type:"boolean"},
    out:{type:"string"},workers:{type:"string"},hours:{type:"string"},"max-jobs":{type:"string"}}});
  const cores = os.availableParallelism();
  const memorySlots = Math.max(1,Math.floor((os.freemem()/2**30-2)/0.5));
  const limit = Math.min(cores,memorySlots);
  const workers = values.workers === undefined ? Math.min(24,Math.max(1,cores-2),limit) : Number(values.workers);
  if (!Number.isInteger(workers) || workers<1 || workers>limit) throw Error("当前可用工作线程范围 1–"+limit);
  const hours = values.hours === undefined ? Infinity : Number(values.hours);
  const maxJobs = values["max-jobs"] === undefined ? Infinity : Number(values["max-jobs"]);
  if (!(hours>0) || (hours!==Infinity && !Number.isFinite(hours)) ||
      !(maxJobs>0 && (Number.isSafeInteger(maxJobs) || maxJobs===Infinity))) throw Error("无效的时间或任务预算");
  const smoke = !!values.smoke;
  return {help:values.help,workers,smoke,hours,maxJobs,
    out:values.out && path.resolve(values.out)};
}

function atomic(file,text) {
  const tmp = file+".tmp";
  fs.writeFileSync(tmp,text);
  fs.renameSync(tmp,file);
}

async function lock(out) {
  const key = hash(process.platform === "win32" ? out.toLowerCase() : out).slice(0,32);
  const endpoint = process.platform === "win32" ? "\\\\.\\pipe\\splendor-oracle-"+key :
    process.platform === "linux" ? "\0splendor-oracle-"+key : path.join(os.tmpdir(),"splendor-"+key+".sock");
  const server = net.createServer(socket => socket.end());
  await new Promise((resolve,reject) => {
    server.once("error",reject);
    server.listen(endpoint,resolve);
  });
  return server;
}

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

async function runJobs(jobs,workers,signal,{save,log,progress},workerFile) {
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

module.exports = {root, hash, options, atomic, lock, runJobs};
