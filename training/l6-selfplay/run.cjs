const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {root,options,hash} = require("../l4-oracle/protocol.cjs");
const {lock} = require("../l4-oracle/run.cjs");
const {runJobs} = require("../l4-oracle/workers.cjs");
const {plan,createCycle} = require("./cycle.cjs");
const {groups,json,pack,verify} = require("./archive.cjs");

async function execute(opt,cfg,prepare) {
  const identity = plan(cfg), {config,signature} = identity;
  const dir = path.join(opt.out,"handoff"), cache = path.join(opt.out,"checkpoints");
  const file = name=>path.join(dir,name);
  const manifest = file("MANIFEST.json"), ledger = path.join(opt.out,"progress.json");
  if (fs.existsSync(manifest)) {
    const saved = JSON.parse(fs.readFileSync(manifest));
    assert.equal(saved.signature,signature,"代码、协议、模型或 Node 版本改变，请使用原版本或另选输出目录");
    assert.deepEqual(saved.config,config);
  } else {
    assert.equal(fs.readdirSync(opt.out).length,0,"请选择专用空目录");
    fs.mkdirSync(dir);
    fs.mkdirSync(cache);
    json(manifest,identity);
  }
  const time = fs.existsSync(ledger)?JSON.parse(fs.readFileSync(ledger)):
    {signature,trainMs:0,finished:{}};
  assert.equal(time.signature,signature);
  const log = e=>fs.appendFileSync(file("RUN.jsonl"),JSON.stringify({time:new Date().toISOString(),...e})+"\n");
  const cycle = createCycle(config), rows = [];
  let done = 0, status = "running", reason = "", stop = "", current = "", training = false;
  const started = performance.now();
  let tick = started, controller;
  function account() {
    const t = performance.now();
    if (training) time.trainMs = Math.min(config.trainMs,time.trainMs+t-tick);
    tick = t;
  }
  function pause() {
    stop = "手动暂停";
    controller?.abort();
  }
  function budget() {
    account();
    if (tick-started>=opt.hours*3600000) stop = "本次运行时限已到";
    if (stop || (training && time.trainMs>=config.trainMs)) controller?.abort();
  }
  const timer = setInterval(()=>{
    budget();
    json(ledger,time);
  },1000);
  const progress = setInterval(()=>console.log(current+"，已保存 "+rows.length+" 项，训练累计 "+
    (time.trainMs/60000).toFixed(1)+" 分钟，RSS "+Math.round(process.memoryUsage.rss()/2**20)+" MiB"),10000);
  process.on("SIGINT",pause);
  log({event:"start",workers:opt.workers,signature});
  try {
    let validate = false;
    for (const [split,jobs] of groups(config.jobs)) {
      const validation = jobs[0].kind==="holdout";
      if (validation ? !validate : reason) continue;
      current = split;
      const todo = [], part = [];
      const checkpoint = j=>path.join(cache,j.index+".json");
      const save = (row,{job})=>{
        cycle.validate(row,job);
        json(checkpoint(job),{row,digest:hash(signature+JSON.stringify(row))});
        rows.push(row);
        part.push(row);
        done++;
        log({event:"saved",index:job.index});
      };
      for (const job of jobs) {
        const f = checkpoint(job);
        if (fs.existsSync(f)) {
          try {
            const {row,digest} = JSON.parse(fs.readFileSync(f));
            assert.equal(digest,hash(signature+JSON.stringify(row)));
            cycle.validate(row,job);
            rows.push(row);
            part.push(row);
            continue;
          } catch (e) {
            fs.renameSync(f,f+".invalid-"+Date.now());
            log({event:"bad-checkpoint",index:job.index,error:e.message});
          }
        }
        todo.push(prepare(cycle.task(job)));
      }
      console.log(split+" 已恢复 "+part.length+"/"+jobs.length);
      if (todo.length) {
        controller = new AbortController();
        account();
        // A missing checkpoint from an already closed stage must remain
        // recoverable even if a later stage exhausted the training budget.
        training = !validation && time.finished[split]===undefined;
        budget();
        await runJobs(todo.slice(0,Math.max(0,opt.maxJobs-done)),opt.workers,controller.signal,
          {save,log,progress:()=>{}},require.resolve("./worker.cjs"));
        account();
        training = false;
        json(ledger,time);
      }
      if (part.length<jobs.length) {
        if (!validation && time.trainMs>=config.trainMs && time.finished[split]===undefined) {
          reason = cycle.stopReason(time.trainMs);
          validate = cycle.lockCandidate();
          log({event:"budget",split,reason,validate});
          continue;
        }
        status = "paused";
        stop ||= "本次任务预算已到";
        break;
      }
      const elapsed = time.finished[split] ?? time.trainMs;
      cycle.complete(jobs,part.sort((a,b)=>a.index-b.index),elapsed);
      time.finished[split] = elapsed;
      json(ledger,time);
      json(file("MODELS.json"),cycle.models());
      if (!validation) {
        reason = cycle.stopReason(elapsed);
        if (reason) validate = cycle.lockCandidate();
      }
      log({event:"stage",split,elapsed,incumbent:cycle.stats().incumbent,reason,validate});
      if (jobs[0].kind==="dev") {
        const gen = cycle.stats().curve.at(-1);
        console.log("第 "+gen.round+" 轮"+(gen.accepted?"晋级":"保留父代")+"，累计生成 "+gen.games+" 局");
      }
    }
    if (status==="running") {
      assert.ok(reason);
      status="complete";
    }
  } catch (e) {
    status="failed";
    stop=e.message;
    log({event:"error",error:e.stack});
  } finally {
    clearInterval(timer);
    clearInterval(progress);
    process.off("SIGINT",pause);
  }
  json(ledger,time);
  rows.sort((a,b)=>a.index-b.index);
  log({event:status,reason:status==="complete"?reason:stop,done,seconds:(performance.now()-started)/1000});
  pack(opt.out,identity,rows,cycle,{status,reason:status==="complete"?reason:stop,
    trainMs:time.trainMs,finished:time.finished,planned:status==="complete"?rows.length:config.jobs.length});
  if (status==="failed") throw Error(stop);
  console.log("核对完成",verify(opt.out),opt.out);
}

async function start(opt,cfg,prepare=task=>task) {
  fs.mkdirSync(opt.out,{recursive:true});
  const guard = await lock(fs.realpathSync(opt.out));
  try { await execute(opt,cfg,prepare); } finally { guard.close(); }
}
function smokeConfig() {
  return {profile:"smoke",rounds:2,batches:2,batchSize:2,devDeals:1,holdoutDeals:1,
    patience:2,trainMs:600000,promote:.03,regress:.05,gain:.05};
}

function settings(args) {
  const opt = options(args);
  const cfg = opt.smoke ? smokeConfig() : {
    profile:"formal",rounds:8,batches:16,batchSize:64,devDeals:32,holdoutDeals:64,
    patience:2,trainMs:2*3600000,promote:.03,regress:.05,gain:.05
  };
  opt.workers = Math.min(16,opt.workers);
  if (!args.some(a=>a==="--out" || a.startsWith("--out="))) {
    opt.out = path.join(root,"offline-results",opt.smoke?"l6-selfplay-smoke":"l6-selfplay-v1");
  }
  return {opt,cfg};
}

async function main() {
  const {opt,cfg} = settings(process.argv.slice(2));
  if (opt.help) return console.log("node training/l6-selfplay/run.cjs [--smoke] [--workers N] [--hours H] [--max-jobs N] [--out DIR]\n默认正式训练，累计上限 2 小时或 8 轮，连续 2 轮未晋级即停。晋级后另计独立验证时间。--hours 只限制本次运行。");
  assert.equal(typeof process.threadCpuUsage,"function","需要支持线程 CPU 计时的 Node.js");
  console.log(cfg.profile,opt.workers+" 线程",opt.out);
  await start(opt,cfg);
}
if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {start,smokeConfig,settings};
