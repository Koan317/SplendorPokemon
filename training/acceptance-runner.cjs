const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), os = require("node:os");
const {execFileSync} = require("node:child_process");
const {gzipSync,gunzipSync} = require("node:zlib");
const {root,options,hash} = require("./l4-oracle/protocol.cjs");
const {atomic,lock} = require("./l4-oracle/run.cjs");
const {runJobs} = require("./l4-oracle/workers.cjs");
const digest = value=>hash(JSON.stringify(value));
const json = value=>JSON.stringify(value,null,2)+"\n";

// Share checkpoints, evidence packaging and replay across offline acceptance stages.
function createRunner({entry,worker,name,description,schedule,checkSeeds,report,summary,preflight,verifySources}) {
  const {models,validate} = require(worker);

  function identity(config) {
    const files = new Set();
    function visit(m) {
      if (files.has(m.filename) || !m.filename.startsWith(root+path.sep)) return;
      files.add(m.filename);
      for (const child of m.children) visit(child);
    }
    visit(entry);
    files.add(path.join(root,"training/l3-adjust/candidate.js"));
    files.add(path.join(root,"training/l4-acceptance/candidate.js"));
    // The simulator loads classic scripts outside the CommonJS module graph.
    for (const file of fs.readdirSync(root)) {
      if (/^game\..+\.js$/.test(file) || ["cards.json","trainers.json"].includes(file)) files.add(path.join(root,file));
    }
    const sources = Object.fromEntries([...files].sort().map(f=>[path.relative(root,f).split(path.sep).join("/"),hash(fs.readFileSync(f))]));
    const snapshots = Object.fromEntries(Object.entries(models).map(([k,v])=>[k,digest(v)]));
    const spec = {config,sources,snapshots,node:process.version};
    let commit = null, commitError = null;
    try { commit = execFileSync("git",["rev-parse","HEAD"],{cwd:root,encoding:"utf8",stdio:"pipe"}).trim(); }
    catch (e) { commitError = e.message; }
    return {spec,signature:digest(spec),commit,commitError};
  }

  function pack(out,id,stage,rows,log) {
    rows.sort((a,b)=>a.job.index-b.job.index);
    const r = report(stage,rows);
    log({event:r.status,completed:r.completed});
    const dir = path.join(out,"handoff"), tar = path.join(out,"RETURN.tar.gz");
    fs.mkdirSync(dir,{recursive:true});
    const files = {"MODELS.json":json(models),"SUMMARY.md":summary(r),"RESULTS.json":json(r),
      "POSITIONS.jsonl.gz":gzipSync(rows.map(x=>JSON.stringify(x)+"\n").join("")),
      "RUN.jsonl":fs.readFileSync(path.join(out,"RUN.jsonl"))};
    const hashes = {};
    for (const [file,data] of Object.entries(files)) {
      atomic(path.join(dir,file),data);
      hashes[file] = hash(data);
    }
    atomic(path.join(dir,"MANIFEST.json"),json({...id,hashes}));
    execFileSync("tar",["-czf",tar+".tmp","-C",dir,"."],{stdio:"pipe"});
    fs.renameSync(tar+".tmp",tar);
    return r;
  }

  function verify(tar,stage) {
    const read = name=>execFileSync("tar",["-xOzf",tar,"./"+name],{maxBuffer:128*2**20});
    const {spec,signature,hashes} = JSON.parse(read("MANIFEST.json"));
    assert.equal(digest(spec),signature);
    assert.equal(signature,identity(stage.config).signature,"Different schedule, source, model or Node version");
    const checked = name=>{
      const data = read(name);
      assert.equal(hash(data),hashes[name],name);
      return data;
    };
    assert.deepEqual(JSON.parse(checked("MODELS.json")),models);
    const parse = data=>data.toString().split("\n").filter(Boolean).map(s=>JSON.parse(s));
    const rows = parse(gunzipSync(checked("POSITIONS.jsonl.gz")));
    for (const row of rows) validate(row,stage.jobs[row.job.index]);
    const r = report(stage,rows);
    assert.deepEqual(JSON.parse(checked("RESULTS.json")),r);
    assert.equal(checked("SUMMARY.md").toString(),summary(r));
    const events = parse(checked("RUN.jsonl"));
    assert.ok(events.every(e=>e.signature===signature));
    assert.equal(events.at(-1).event,r.status);
    assert.equal(events.at(-1).completed,r.completed);
    return r;
  }

  async function execute(opt,stage,signal) {
    const {out} = opt, current = identity(stage.config), checks = checkSeeds(stage.config);
    fs.mkdirSync(out,{recursive:true});
    const guard = await lock(fs.realpathSync(out));
    try {
      const file = path.join(out,"identity.json"), cache = path.join(out,"checkpoints");
      if (!fs.existsSync(file)) {
        assert.equal(fs.readdirSync(out).length,0,"Use an empty output directory");
        atomic(file,json(current));
      }
      const id = JSON.parse(fs.readFileSync(file));
      const {signature} = id;
      assert.equal(signature,digest(id.spec));
      assert.equal(signature,current.signature,"模型、代码、配置或 Node 版本已改变，请使用原版本恢复");
      fs.mkdirSync(cache,{recursive:true});
      const log = event=>fs.appendFileSync(path.join(out,"RUN.jsonl"),
        JSON.stringify({...event,signature,time:new Date().toISOString()})+"\n");
      const rows = [], pending = [];
      const stored = new Set(fs.readdirSync(cache).filter(x=>x.endsWith(".json")));
      const checkpoint = j=>path.join(cache,j.index+".json");
      for (const job of stage.jobs) {
        if (!stored.delete(job.index+".json")) { pending.push(job); continue; }
        const {row,sha256} = JSON.parse(fs.readFileSync(checkpoint(job)));
        assert.equal(digest({signature,row}),sha256,"损坏的断点 "+job.index);
        validate(row,job);
        rows.push(row);
      }
      assert.equal(stored.size,0,"存在未匹配断点");
      const tasks = pending.slice(0,opt.maxJobs), tar = path.join(out,"RETURN.tar.gz");
      log({event:"start",workers:opt.workers,restored:rows.length,scheduled:tasks.length,checks,
        cpu:os.cpus()[0].model,platform:process.platform,commit:current.commit,commitError:current.commitError});
      try {
        if (tasks.length && fs.existsSync(tar)) fs.renameSync(tar,tar+".previous");
        const callbacks = {log,progress:()=>{},save(row,job) {
          validate(row,job);
          atomic(checkpoint(job),JSON.stringify({row,sha256:digest({signature,row})}));
          rows.push(row);
          if (rows.length%32===0) console.log(rows.length+"/"+stage.jobs.length);
        }};
        if (tasks.length && !signal.aborted) {
          preflight?.(stage,rows);
          await runJobs(tasks,opt.workers,signal,callbacks,worker);
        }
        return pack(out,id,stage,rows,log);
      } catch (e) {
        log({event:"failed",error:e.message});
        throw e;
      }
    } finally { guard.close(); }
  }

  async function main(args) {
    const full = args.includes("--full"), check = args.includes("--verify");
    const opt = options(args.filter(a=>a!=="--full" && a!=="--verify"));
    if (opt.help) return console.log("node "+path.relative(root,entry.filename).split(path.sep).join("/")+" (--smoke | --full) [--verify]"+
      " [--workers N] [--max-jobs N] [--hours H] [--out DIR]\n"+description+"Ctrl+C 暂停，原命令恢复。");
    assert.ok(full!==opt.smoke,"请选择 --full 或 --smoke");
    assert.ok(opt.workers<=24 && (opt.hours===Infinity || opt.hours*3600000<2**31));
    // Historical full runs require the original runtime. Smoke runs use the current build.
    if (full) verifySources?.();
    const stage = schedule(opt.smoke);
    if (!args.some(a=>a==="--out" || a.startsWith("--out="))) {
      opt.out = path.join(root,"offline-results",name+"-"+stage.config.profile+"-v"+stage.config.version);
    }
    const tar = path.join(opt.out,"RETURN.tar.gz");
    const done = r=>console.log("已核验",r.status,r.completed,r.quality,tar);
    if (check) return done(verify(tar,stage));
    const controller = new AbortController();
    const pause = ()=>controller.abort();
    const timer = Number.isFinite(opt.hours)?setTimeout(pause,opt.hours*3600000):null;
    process.on("SIGINT",pause);
    try {
      console.log(stage.config.profile,opt.workers+" 线程",opt.out);
      const r = await execute(opt,stage,controller.signal);
      console.log("正在回放归档，复核动作、赢家和门槛。");
      assert.deepEqual(verify(tar,stage),r);
      done(r);
    } finally { clearTimeout(timer); process.off("SIGINT",pause); }
  }
  return {main,identity,verify};
}
module.exports = {createRunner};
