const fs = require("node:fs");
const path = require("node:path");
const net = require("node:net");
const os = require("node:os");
const {execFileSync} = require("node:child_process");
const {Readable} = require("node:stream");
const {pipeline} = require("node:stream/promises");
const {createGzip} = require("node:zlib");
const assert = require("node:assert/strict");
const {options,manifest,jobsFor,splits,hash} = require("./protocol.cjs");
const {runJobs} = require("./workers.cjs");
const {verify,selectRules,describe,actionStats} = require("./report.cjs");

function atomic(file,text) {
  const tmp = file+".tmp";
  fs.writeFileSync(tmp,text);
  fs.renameSync(tmp,file);
}
const json = (file,obj) => atomic(file,JSON.stringify(obj,null,2)+"\n");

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

async function batch(opt) {
  fs.mkdirSync(opt.out,{recursive:true});
  const guard = await lock(fs.realpathSync(opt.out));
  try {await lockedBatch(opt);} finally {guard.close();}
}

async function lockedBatch(opt) {
  const handoff = path.join(opt.out,"handoff"), cache = path.join(opt.out,"checkpoints");
  const manFile = path.join(handoff,"MANIFEST.json");
  if (!fs.existsSync(manFile) && fs.readdirSync(opt.out).some(name => !["handoff","checkpoints"].includes(name))) {
    throw Error("请选择专用的空输出目录。");
  }
  fs.mkdirSync(handoff,{recursive:true});
  fs.mkdirSync(cache,{recursive:true});
  const identity = manifest(opt.smoke);
  if (fs.existsSync(manFile)) {
    const saved = JSON.parse(fs.readFileSync(manFile));
    for (const field of ["signature","sources","config","models","node"]) assert.deepEqual(saved[field],identity[field],
      "版本、配置或清单不一致。请恢复原版本或指定新的 --out。");
  } else json(manFile,identity);
  const config = identity.config;
  const rules = Object.fromEntries(config.players.map(n => [n,Object.keys(config.rules)]));
  const stages = {}, allRows = [];
  const limit = Object.values(config.sets).flat().length*config.players.reduce((s,n) => s+(config.allSeats ? n : 1),0);
  let newJobs = 0, trajectories = 0, restored = 0, status = "running", reason = "", phase = "", positionsSha256;
  const started = Date.now(), signal = new AbortController();
  const log = event => fs.appendFileSync(path.join(handoff,"RUN.jsonl"),JSON.stringify({time:new Date().toISOString(),...event})+"\n");
  function pause(why) {reason = why; signal.abort();}
  const interrupt = () => pause("用户中断");
  process.on("SIGINT",interrupt);
  const pct = n => (n*100).toFixed(2);
  function snapshot() {
    const complete = status === "complete";
    json(path.join(handoff,"RESULTS.json"),{signature:identity.signature,profile:config.profile,status,reason,
      completed:allRows.length,planned:limit,phase,stages,positionsSha256});
    const lines = ["# L4 单步动作收益诊断","",`状态 ${status}，已核验 ${allRows.length}/${limit} 个位置。${reason}`,
      "",`工程正确性：已保存的位置均覆盖全部合法动作，各分支均按正式规则在 600 步内终局。配置为 ${config.profile}。`,
      "", "模型质量：本批评估固定续局策略下改变一步的收益。L4 发布质量需另外验收。"];
    if (complete && !opt.smoke) {
      lines.push("","| 人数 | 位置 | 改选 | 原 L4 胜场 | Oracle 胜场 | 配对数 | 胜率差及 95% 区间（百分点） |",
        "|---:|---:|---:|---:|---:|---:|---:|");
      for (const n of config.players) {
        const r = stages.holdout[n].metrics[0];
        lines.push(`| ${n} | ${r.positions} | ${r.changes} | ${r.before} | ${r.after} | ${r.pairs} | ${pct(r.gain)} [${r.ci95.map(pct).join(", ")}] |`);
      }
      lines.push("","实验结论");
      for (const n of config.players) {
        const r = stages.holdout[n].metrics[0];
        const statement = r.ci95[0]>0 ? "有可复现的单步收益。" : r.ci95[1]<0 ? "所选策略出现负收益。" : "尚不能区分小幅增益、持平或退步。";
        lines.push("",`- ${n} 人桌：${statement}在原始牌序另行复核，${r.original.positions} 对中净增 ${r.original.net} 胜。选中原 L4 排名第四及以后的动作 ${r.outsideThree} 次。同样本选优的乐观参考为 ${pct(r.searchMaxGain)} 个百分点；在来源洗牌独立的假设下，平均单步可提升空间的保守单侧 95% 上界为 ${pct(r.localUpper95)} 个百分点。`);
      }
    } else lines.push("",opt.smoke ? "实验结论：冒烟数据仅用于验证流程。" : "实验结论：等待全部独立留出位置完成。");
    lines.push("","未解决：固定对手、有限牌序和只改一步限制了结论；未测全局最优、整局部署胜率或 L5 强度。");
    atomic(path.join(handoff,"SUMMARY.md"),lines.join("\n")+"\n");
  }
  const timer = setInterval(() => {
    const elapsed = (Date.now()-started)/1000;
    if (elapsed>=opt.hours*3600 && !signal.signal.aborted) pause("达到本次时间预算");
    const eta = newJobs ? Math.ceil((limit-allRows.length)*elapsed/newJobs/60)+" 分钟" : "等待首批位置";
    console.log(`[${phase}] ${allRows.length}/${limit} 个位置，本次续局 ${trajectories}，进程 RSS ${Math.round(process.memoryUsage.rss()/2**20)} MiB，剩余粗估 ${eta}`);
  },10000);
  log({event:"start",workers:opt.workers,profile:config.profile,hours:Number.isFinite(opt.hours)?opt.hours:null});
  try {
    for (const split of splits) {
      phase = split;
      const jobs = jobsFor(config,split,rules);
      const todo = [], rows = [];
      const file = job => path.join(cache,job.index+".json");
      for (const job of jobs) {
        if (fs.existsSync(file(job))) {
          try {
            const entry = JSON.parse(fs.readFileSync(file(job)));
            assert.equal(entry.digest,hash(identity.signature+JSON.stringify(entry.row)));
            verify(entry.row,job);
            rows.push(entry.row);
            allRows.push(entry.row);
            restored++;
            continue;
          } catch (error) {
            fs.renameSync(file(job),file(job)+".invalid-"+Date.now());
            log({event:"invalid-checkpoint",job:job.index,error:error.message});
          }
        }
        todo.push(job);
      }
      console.log(`${split}：恢复 ${rows.length}/${jobs.length} 个位置，使用 ${opt.workers} 个工作线程。`);
      snapshot();
      await runJobs(todo.slice(0,opt.maxJobs-newJobs),opt.workers,signal.signal,{
        progress:num => {trajectories+=num;},log,
        save(row,job) {
          verify(row,job);
          atomic(file(job),JSON.stringify({digest:hash(identity.signature+JSON.stringify(row)),row}));
          log({event:"checkpoint",index:job.index,split,legal:row.ids.length});
          rows.push(row);
          allRows.push(row);
          newJobs++;
        }});
      if (rows.length!==jobs.length) {status="paused"; reason ||= "达到本次位置预算"; break;}
      rows.sort((a,b) => a.job.index-b.job.index);
      stages[split] = {};
      for (const n of config.players) {
        const scoped = rows.filter(r => r.job.n === n);
        const metrics = rules[n].map(key => describe(scoped,key));
        const selected = selectRules(scoped,rules[n],split==="discovery" ? config.keepDiscovery : config.keepDevelopment);
        stages[split][n] = {metrics,selected};
        rules[n] = selected;
      }
      log({event:"freeze",split,rules});
    }
    if (allRows.length===limit) status="complete";
  } catch (error) {
    status="failed";
    reason=error.message;
    log({event:"failed",phase,error:error.stack});
  } finally {clearInterval(timer); process.off("SIGINT",interrupt);}
  allRows.sort((a,b) => a.job.index-b.job.index);
  const detail = path.join(handoff,"POSITIONS.jsonl.gz");
  function* records() {
    for (const row of allRows) yield JSON.stringify({...row,actions:actionStats(row)})+"\n";
  }
  await pipeline(Readable.from(records()),createGzip(),fs.createWriteStream(detail+".tmp"));
  fs.renameSync(detail+".tmp",detail);
  positionsSha256 = hash(fs.readFileSync(detail));
  log({event:status,reason,newJobs,restored,elapsedSeconds:(Date.now()-started)/1000});
  snapshot();
  const bundle = path.join(opt.out,"RETURN.tar.gz");
  try {
    execFileSync("tar",["-czf",bundle+".tmp","-C",handoff,"."],{stdio:"pipe"});
    fs.renameSync(bundle+".tmp",bundle);
    console.log(status,bundle);
  } catch (error) {
    // A previous partial archive must never be mistaken for this run's deliverable.
    if (fs.existsSync(bundle)) fs.renameSync(bundle,bundle+".previous-"+Date.now());
    console.log(status,"请压缩整个目录",handoff,error.message);
  }
  if (status==="failed") throw Error(reason);
}

async function main() {
  const opt = options(process.argv.slice(2));
  if (opt.help) {
    console.log("node training/l4-oracle/run.cjs [--workers N] [--hours H] [--max-jobs N] [--out DIR] [--smoke]\n同一输出目录自动续跑。默认运行固定正式预算；--smoke 使用隔离的小样本目录。");
    return;
  }
  await batch(opt);
}
if (require.main===module) main().catch(error => {console.error(error);process.exitCode=1;});
module.exports = {atomic,lock};
