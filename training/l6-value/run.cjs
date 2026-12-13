const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {root,options} = require("../l4-oracle/protocol.cjs");
const {atomic,lock} = require("../l4-oracle/run.cjs");
const {runJobs} = require("../l4-oracle/workers.cjs");
const {digest} = require("../l6-routes/learning.cjs");
const {createCycle} = require("./cycle.cjs");
const {validate} = require("./worker.cjs");
const {manifest,checkSeeds,pack,verify} = require("./archive.cjs");

function settings(args,inputs=false) {
  const full = args.includes("--full"), check = args.includes("--verify");
  const opt = options(args.filter(a=>a!=="--full" && a!=="--verify"));
  if (!opt.help) assert.ok(full!==opt.smoke,"请选择 --full 或 --smoke");
  assert.ok(opt.workers<=24 && (opt.hours===Infinity || opt.hours*3600000<2**31));
  const profile = opt.smoke?"smoke":"formal";
  if (!args.some(a=>a==="--out" || a.startsWith("--out="))) {
    opt.out = path.join(root,"offline-results",(inputs?"l6-inputs-":"l6-value-")+profile+"-v1");
  }
  return {...opt,profile,check,inputs};
}

async function execute(opt,signal) {
  const {out,profile} = opt, current = manifest(profile,opt.inputs);
  const checks = checkSeeds(current.spec.config);
  fs.mkdirSync(out,{recursive:true});
  const guard = await lock(fs.realpathSync(out));
  try {
    const file = path.join(out,"identity.json"), cache = path.join(out,"checkpoints");
    if (!fs.existsSync(file)) {
      assert.equal(fs.readdirSync(out).length,0,"请选择专用空目录");
      atomic(file,JSON.stringify(current));
    }
    const id = JSON.parse(fs.readFileSync(file));
    const {signature,spec} = id;
    assert.equal(digest(spec),signature);
    assert.equal(signature,current.signature,"模型、代码、配置或 Node 版本改变，请使用原版本恢复");
    fs.mkdirSync(cache,{recursive:true});
    const log = event=>fs.appendFileSync(path.join(out,"RUN.jsonl"),
      JSON.stringify({...event,signature,time:new Date().toISOString()})+"\n");
    const tar = path.join(out,"RETURN.tar.gz");
    const cycle = createCycle(spec.config), rows = [];
    const stored = new Set(fs.readdirSync(cache).filter(f=>f.endsWith(".json")));
    const name = j=>j.index+".json";
    const checkpoint = j=>path.join(cache,name(j));
    const seal = row=>digest({signature,row});
    let remaining = opt.maxJobs, stage;
    log({event:"start",workers:opt.workers,checks,commit:current.commit,commitError:current.commitError,
      environment:current.environment,restored:stored.size,maxJobs:remaining,hours:opt.hours});
    try {
      while ((stage=cycle.next())) {
        const {tasks,s} = stage, pending = [], part = [];
        for (const task of tasks) {
          const {job} = task;
          if (!stored.delete(name(job))) {
            pending.push(task);
            continue;
          }
          const saved = JSON.parse(fs.readFileSync(checkpoint(job)));
          assert.equal(seal(saved.row),saved.sha256,"损坏的断点 "+job.index);
          validate(saved.row,task);
          part.push(saved.row);
        }
        if (pending.length) {
          assert.equal(stored.size,0,"后续阶段存在未匹配断点");
          const todo = pending.slice(0,remaining);
          if (todo.length && !signal.aborted) {
            if (fs.existsSync(tar)) fs.renameSync(tar,tar+".previous");
            console.log(s.id,"已恢复",part.length,"新增预算",todo.length);
            await runJobs(todo,opt.workers,signal,{log,progress:()=>{},save(row,task) {
              validate(row,task);
              atomic(checkpoint(task.job),JSON.stringify({sha256:seal(row),row}));
              part.push(row);
              remaining--;
              if (part.length%32===0) console.log(s.id,part.length+"/"+tasks.length);
            }},require.resolve("./worker.cjs"));
          }
        }
        part.sort((a,b)=>a.index-b.index);
        rows.push(...part);
        if (part.length<tasks.length) break;
        cycle.complete(stage,part);
        const state = digest(cycle.state());
        const marker = path.join(out,s.id+".sha256");
        if (fs.existsSync(marker)) assert.equal(fs.readFileSync(marker,"utf8"),state,"阶段快照不一致");
        else atomic(marker,state);
        log({event:"stage",stage:s.id,state,restored:!pending.length,completed:rows.length});
        if (s.kind==="dev") {
          const {curve,reason} = cycle.stats();
          console.log(s.id,opt.smoke?"工程冒烟":curve.at(-1).stats.tracks.search.promote?"晋级":"未晋级",reason);
        }
      }
      assert.equal(stored.size,0,"停止后仍有多余断点");
      return pack(out,id,cycle,rows,log);
    } catch (e) {
      log({event:"failed",error:e.message});
      throw e;
    }
  } finally { guard.close(); }
}

async function main(args,inputs=false) {
  const opt = settings(args,inputs);
  const entry = inputs?"l6-inputs":"l6-value";
  if (opt.help) return console.log("node training/"+entry+"/run.cjs (--smoke | --full) [--verify] [--workers N]"+
    " [--max-jobs N] [--hours H] [--out DIR]\n最多四轮。Ctrl+C 暂停，原命令恢复。");
  const tar = path.join(opt.out,"RETURN.tar.gz");
  if (opt.check) {
    const r = verify(tar,opt.profile,inputs);
    return console.log("已核验",r.status,r.completed,r.quality,tar);
  }
  console.log(opt.profile,opt.workers+" 线程",opt.out);
  const controller = new AbortController();
  const pause = ()=>controller.abort();
  process.on("SIGINT",pause);
  const timer = Number.isFinite(opt.hours)?setTimeout(pause,opt.hours*3600000):null;
  try {
    const r = await execute(opt,controller.signal);
    console.log("正在回放归档，复核更新与晋级。");
    assert.deepEqual(verify(tar,opt.profile,inputs),r);
    console.log("已核验",r.status,r.completed,r.quality,tar);
  } finally {
    clearTimeout(timer);
    process.off("SIGINT",pause);
  }
}
if (require.main===module) main(process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
module.exports = {settings,execute,main};
