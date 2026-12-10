const test=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const os=require("node:os");
const path=require("node:path");
const {gunzipSync}=require("node:zlib");
const {execFileSync}=require("node:child_process");
const sim=require("../game.simulation.cjs");
const {compare,secondWeight}=require("../training/l6-reply/search.cjs");
const {picks}=require("../training/l6-reply/worker.cjs");
const {summarize,paired,summary}=require("../training/l6-reply/report.cjs");
const {hash}=require("../training/l4-oracle/protocol.cjs");
const {plan}=require("../training/l6-reply/plan.cjs");
const {rankedActions}=require("../training/l6-search.cjs");
const {frozen}=require("../training/l6-features/positions.cjs");

test("replay common first path, opponent second reply and charged transitions against the real engine",()=>{
  const game=sim.createSimulation(2,113),original=JSON.stringify(game);
  const r=compare(game),seat=game.currentPlayerIndex;
  assert.equal(JSON.stringify(game),original);
  assert.ok(r.evidence.every(l=>l.reply));
  for(const l of r.evidence) {
    const b=JSON.parse(original),f=l.reply;
    for(let i=0;i<l.path.length;i++) {
      if(i>0) assert.equal(l.path[i],rankedActions(b)[0]);
      if(i===f.prefix) {
        assert.notEqual(b.currentPlayerIndex,seat);
        assert.equal(f.path[0],rankedActions(b)[1]);
        const alt=sim.simulateGameAction(b,f.path[0]);
        for(const id of f.path.slice(1)) {
          assert.equal(id,rankedActions(alt)[0]); sim.applyGameAction(alt,id);
        }
        assert.equal(f.value,frozen(alt,seat));
        assert.equal(f.path.length+f.prefix,10);
      }
      sim.applyGameAction(b,l.path[i]);
    }
    assert.equal(l.scores.A,frozen(b,seat));
    for(const id of l.extension) {
      assert.equal(id,rankedActions(b)[0]);sim.applyGameAction(b,id);
    }
    assert.equal(l.scores.C,frozen(b,seat));
    assert.equal(l.scores.Bworst,Math.min(l.scores.A,f.value));
    assert.equal(f.weight,secondWeight(...f.utility));
    assert.equal(l.scores.Bexpected,l.scores.A+f.weight*(f.value-l.scores.A));
  }
  assert.equal(r.costs.A.copies,4);assert.equal(r.costs.B.copies,8);assert.equal(r.costs.C.copies,4);
  assert.equal(r.costs.B.actions,r.evidence.reduce((n,l)=>n+l.allowance,0));
  assert.equal(r.costs.B.actions,r.costs.C.actions);
  for(const c of Object.values(r.costs)) assert.ok(c.cpuUs===c.userUs+c.systemUs && c.cpuUs>=0 && c.wallMs>0);
});
test("terminal stops and stable ties do not invent a reply or consume padding",()=>{
  const b=sim.createSimulation(2,11);
  b.currentPlayerIndex=1; b.endTriggered=true; b.endTriggerTurn=b.turn;
  const r=compare(b);
  for(const l of r.evidence) {
    assert.equal(l.reply,null);assert.deepEqual(l.extension,[]);
    assert.ok(l.path.length<10);assert.ok([0,1].includes(l.scores.A));
    assert.deepEqual(Object.values(l.scores),Array(4).fill(l.scores.A));
  }
  assert.equal(secondWeight(0.7,0.7),0.5);
  assert.ok(secondWeight(0.8,0.2)<0.1);
  const tied={evidence:Array(4).fill({scores:{A:1,Bworst:1,Bexpected:1,C:1}})};
  assert.deepEqual(Object.values(picks([tied,tied])),[0,0,0,0]);
});
test("public labels count paired flips by world; inference keeps same-seed roots together",()=>{
  const row=seed=>({seed,public:{picks:{A:0,Bworst:1},labels:[[0,1],[1,0],[0,1]]}});
  const c=paired([row(10),row(10),row(20)],"public","Bworst","A");
  assert.deepEqual([c.different,c.rescued,c.lost,c.net,c.gain.seeds,c.outcomes],[3,6,3,3,2,9]);
});
test("the development screen requires positive source evidence even if public gains are positive",()=>{
  const cost={actions:4,copies:4,cpuUs:0,userUs:0,systemUs:0,wallMs:1};
  const world={costs:{A:cost,B:cost,C:cost},evidence:[]};
  const screen=trueLabel=>summarize("development",[1,2].map(seed=>{
    const choices={A:0,C:0,Bworst:0,Bexpected:1};
    return {seed,source:world,worlds:[world],known:{picks:choices,labels:[[0,trueLabel]]},
      public:{picks:choices,labels:[[0,1]]}};
  })).supported;
  assert.deepEqual(screen(0),[]);assert.deepEqual(screen(1),["Bexpected"]);
});
const archivesPresent=["l4-oracle-v1","l6-diagnostic-v1"].every(dir=>
  fs.existsSync(path.resolve(__dirname,"../offline-results",dir,"handoff","POSITIONS.jsonl.gz")));
test("only fixed-four old development roots are scheduled; scoring and checking orders are disjoint",
  {skip:archivesPresent?false:"requires the two formal offline archives"},()=>{
  const {tasks,identity}=plan(false);
  assert.equal(tasks.length,26);assert.equal(identity.config.excluded.length,6);
  assert.equal(new Set(tasks.map(t=>t.job.seed)).size,16);
  for(const t of tasks) {
    assert.equal(t.job.split,"development");
    assert.equal(t.ids.length,4);assert.equal(t.labelsByWorld.length,24);
    assert.equal(new Set([...t.checkSeeds,...t.sampled.map(w=>w.seed)]).size,48);
  }
});
test("two tiny archived roots resume with verified source and public handoff",t=>{
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),"l6-reply-"));
  t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
  const run=(...extra)=>execFileSync(process.execPath,[require.resolve("../training/l6-reply/run.cjs"),
    "--smoke","--workers","1","--out",dir,...extra]);
  const read=name=>fs.readFileSync(path.join(dir,"handoff",name));
  run("--max-jobs","1");assert.equal(JSON.parse(read("RESULTS.json")).status,"paused");
  const before=fs.readFileSync(path.join(dir,"checkpoints","0.json"));
  run();
  assert.deepEqual(fs.readFileSync(path.join(dir,"checkpoints","0.json")),before);
  const result=JSON.parse(read("RESULTS.json")),raw=read("POSITIONS.jsonl.gz");
  assert.equal(result.status,"complete");assert.equal(hash(raw),result.positionsSha256);
  const rows=gunzipSync(raw).toString().trimEnd().split("\n").map(JSON.parse);
  assert.equal(rows.length,2);
  for(const r of rows) {
    assert.deepEqual(r.public.picks,picks(r.worlds));assert.deepEqual(r.known.picks,picks([r.source]));
    assert.equal(r.worlds.length,1);assert.equal(r.public.labels.length,1);
  }
  assert.deepEqual(summarize("development",rows),result.stats.development);
  assert.ok(summary("complete","",rows,2,result.stats,false).includes("总 CPU"));
  assert.ok(fs.existsSync(path.join(dir,"RETURN.tar.gz")));
});
