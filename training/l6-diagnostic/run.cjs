const fs=require("node:fs");
const path=require("node:path");
const {execFileSync}=require("node:child_process");
const {gzipSync}=require("node:zlib");
const assert=require("node:assert/strict");
const {root,options,hash}=require("../l4-oracle/protocol.cjs");
const {lock,atomic}=require("../l4-oracle/run.cjs");
const {runJobs}=require("../l4-oracle/workers.cjs");
const {plan}=require("./plan.cjs");
const {summarize}=require("./statistics.cjs");

function summary(status,reason,rows,total,stats,smoke) {
  const lines=["# L4–L6 性能瓶颈诊断","",`状态 ${status}，已核验 ${rows.length}/${total} 个位置。${reason}`,
    "","工程检查：已保存的位置通过历史重放、真实剩余牌库成员、公开观测及合法动作一致性检查。",
    "","质量结论：本批比较同一局面的单步选择。另见 RESULTS.json 的桌型、回合阶段、实际牌序及配对差值。"];
  if (status!=="complete" || smoke) return lines.concat("","正式质量结论待完整正式批次。").join("\n");
  const fmt=e=>e ? (100*e.mean).toFixed(2)+(e.ci95?" ["+e.ci95.map(v=>(v*100).toFixed(2)).join(", ")+"]":" [样本不足]") : "无数据";
  for (const [split,tables] of Object.entries(stats)) {
    lines.push("",split==="fresh"?"## 新洗牌验证":"## 旧开发位置","",
      "各候选范围在独立牌序上相对原 L4 的实测净胜场 / 配对数，以及平均胜率差（百分点）与区间。",
      "","| 人数 | 范围 | 净胜场 / 配对数 | 胜率差 |","|---:|---|---:|---:|");
    for (const [n,{all:s}] of Object.entries(tables)) for (const key of Object.keys(s.restrictionLoss)) {
      const g=s.gain[key];lines.push(`| ${n} | ${key} | ${g.netWins}/${g.pairs} | ${fmt(g)} |`);
    }
    lines.push("",
      "各差值为百分点与逐项 95% 区间。范围列为全范围减 L6 候选；策略、深度和截断列均保持候选不变。",
      "","| 人数/阶段 | 全范围相对原 L4 | 范围损失 | 焦点 L4−L3（十步） | 二十步−十步（L4） | 终局−二十步（L4） |",
      "|---|---:|---:|---:|---:|---:|");
    for (const [n,phases] of Object.entries(tables)) for (const [phase,s] of Object.entries(phases)) if(s) {
      lines.push(`| ${n}/${phase} | ${fmt(s.gain.all)} | ${fmt(s.restrictionLoss.l6)} | ${fmt(s.controlled["l4d10-l3d10"])} | ${fmt(s.controlled["l4d20-l4d10"])} | ${fmt(s.controlled["terminal-l4d20"])} |`);
    }
  }
  lines.push("","## 牌序解释","","下列为全范围选法相对原 L4 的配对收益。原牌序每个位置只有一个结果；新采牌序平均了多个可能未来。来源局面的阶段抽样也可能影响真实牌序分布。",
    "","| 新验证人数 | 新采牌序 | 来源牌序 | 两者之差 |","|---|---:|---:|---:|");
  for (const [n,p] of Object.entries(stats.fresh)) {
    const r=p.all.gain.all;
    lines.push(`| ${n} | ${fmt(r)} | ${fmt(r.original)} | ${fmt(r.sampleMinusOriginal)} |`);
  }
  for (const [n,p] of Object.entries(stats.fresh)) {
    const ci=p.all.gain.all.sampleMinusOriginal.ci95;
    if (ci) lines.push("",`${n} 人桌：${ci[0]>0 || ci[1]<0 ? "同一位置配对后，收益差的区间仍排除零，应进一步检查来源局面选择与未来牌序的关联。" : "同一位置配对后，收益差的区间包含零，现有来源洗牌数量不足以确认系统差异。"}`);
  }
  lines.push("","区间跨零时无法确认两种收益有系统差异。成员与历史检查只能排除不相容牌序；各牌堆下一张牌落入排序前半区的频率偏差及区间见 sampling，各牌身份频数在逐位置文件。差异本身不能证明采样器有偏。",
    "","未解决：固定对手、有限牌序、单步改选与逐项区间不能证明全局最优；收到结果后再决定整改。");
  return lines.join("\n");
}

async function main() {
  const argv=process.argv.slice(2), opt=options(argv);
  if (opt.help) return console.log("node training/l6-diagnostic/run.cjs [--workers N] [--hours H] [--max-jobs N] [--smoke] [--out DIR]");
  if (!argv.some(a=>a==="--out" || a.startsWith("--out="))) opt.out=path.join(root,"offline-results",opt.smoke?"l6-diagnostic-smoke":"l6-diagnostic-v1");
  fs.mkdirSync(opt.out,{recursive:true});
  const guard=await lock(fs.realpathSync(opt.out));
  try {await run(opt);} finally {guard.close();}
}

async function run(opt, protocol={plan,summary,stages:["development","fresh"],summarize:(_,rows)=>summarize(rows),worker:require.resolve("./position.cjs")}) {
  const {tasks,identity}=protocol.plan(opt.smoke);
  const dir=path.join(opt.out,"handoff"), cache=path.join(opt.out,"checkpoints");
  const file=name=>path.join(dir,name);
  if (!fs.existsSync(file("MANIFEST.json")) && fs.readdirSync(opt.out).length) throw Error("请选择专用空目录。");
  fs.mkdirSync(dir,{recursive:true});fs.mkdirSync(cache,{recursive:true});
  const write=(name,data)=>atomic(file(name),JSON.stringify(data,null,2)+"\n");
  if (fs.existsSync(file("MANIFEST.json"))) {
    const saved=JSON.parse(fs.readFileSync(file("MANIFEST.json")));
    for (const k of ["signature","config","sources","models","node"]) assert.deepEqual(saved[k],identity[k],"版本或数据已变更，请使用原版本或另选输出目录");
  } else write("MANIFEST.json",identity);
  const log=e=>fs.appendFileSync(file("RUN.jsonl"),JSON.stringify({time:new Date().toISOString(),...e})+"\n");
  const rows=[], stats={}, controller=new AbortController();
  let status="running",reason="",done=0,worlds=0;
  let planned=tasks.length;
  const start=Date.now();
  const pause=()=>{reason="手动暂停";controller.abort();};
  process.on("SIGINT",pause);
  const timer=setInterval(()=>{
    if ((Date.now()-start)/36e5>=opt.hours && !controller.signal.aborted) {reason="本次时间预算到达";controller.abort();}
    console.log(`已保存 ${rows.length}/${tasks.length} 个位置，本次处理牌序 ${worlds}，RSS ${Math.round(process.memoryUsage.rss()/2**20)} MiB`);
  },10000);
  log({event:"start",workers:opt.workers});
  try {
    for (const split of protocol.stages) {
      const todo=[];
      const group=tasks.filter(t=>t.job.split===split);
      for (const t of group) {
        const f=path.join(cache,t.job.index+".json");
        if (fs.existsSync(f)) {
          try {
            const {row,digest}=JSON.parse(fs.readFileSync(f));
            assert.equal(digest,hash(identity.signature+JSON.stringify(row)));
            for(const key of ["index","seed","n","seat","split","category"]) {
              if(t.job[key]!==undefined) assert.equal(row[key],t.job[key]);
            }
            rows.push(row);continue;
          } catch (e) {fs.renameSync(f,f+".invalid-"+Date.now());log({event:"bad-checkpoint",index:t.job.index,error:e.message});}
        }
        todo.push(protocol.prepare ? protocol.prepare(t,rows) : t);
      }
      console.log(`${split}：恢复 ${group.length-todo.length}/${group.length}，使用 ${opt.workers} 个线程`);
      await runJobs(todo.slice(0,opt.maxJobs-done),opt.workers,controller.signal,{
        progress:n=>{worlds+=n;},log,save(row,{job}) {
          assert.equal(row.index,job.index);
          atomic(path.join(cache,job.index+".json"),JSON.stringify({digest:hash(identity.signature+JSON.stringify(row)),row}));
          log({event:"saved",index:row.index});rows.push(row);done++;
        }},protocol.worker);
      const collected=rows.filter(r=>r.split===split).sort((a,b)=>a.index-b.index);
      if (collected.length<group.length) {status="paused";reason||="本次位置预算到达";break;}
      stats[split]=protocol.summarize(split,collected);
      const stop=protocol.stopAfter?.(split,stats);
      if (stop) {reason=stop;planned=rows.length;break;}
    }
    if(rows.length===planned) status="complete";
  } catch(e) {status="failed";reason=e.message;log({event:status,error:e.stack});}
  finally {clearInterval(timer);process.off("SIGINT",pause);}
  rows.sort((a,b)=>a.index-b.index);
  const details=gzipSync(rows.map(r=>JSON.stringify(r)+"\n").join(""));
  atomic(file("POSITIONS.jsonl.gz"),details);
  for (const [name,value] of Object.entries(protocol.artifacts?.(rows,stats) || {})) write(name,value);
  write("RESULTS.json",{signature:identity.signature,profile:identity.config.profile,status,reason,
    planned,completed:rows.length,positionsSha256:hash(details),stats});
  atomic(file("SUMMARY.md"),protocol.summary(status,reason,rows,planned,stats,opt.smoke)+"\n");
  log({event:status,reason,done,seconds:(Date.now()-start)/1000});
  const bundle=path.join(opt.out,"RETURN.tar.gz");
  try {
    execFileSync("tar",["-czf",bundle+".tmp","-C",dir,"."],{stdio:"pipe"});
    fs.renameSync(bundle+".tmp",bundle);console.log(status,bundle);
  } catch(e) {
    if(fs.existsSync(bundle)) fs.renameSync(bundle,bundle+".previous-"+Date.now());
    console.log(status,"请压缩整个目录",dir,e.message);
  }
  if (status==="failed") throw Error(reason);
}
if(require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={run};
