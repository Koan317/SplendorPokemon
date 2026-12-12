const test = require("node:test"), assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const {gunzipSync} = require("node:zlib");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const sim = require("../game.simulation.cjs");
const {root,hash} = require("../training/l4-oracle/protocol.cjs");
const {opponentId} = require("../training/shallow-rules/worker.cjs");
const {arms,evidence,predict,observe,select,forecast} = require("../training/l6-continuation/policy.cjs");
const {development,evaluate,summary} = require("../training/l6-continuation/report.cjs");
const {makeCache} = require("../training/l6-continuation/worker.cjs");
const {protocol,fresh} = require("../training/l6-continuation/run.cjs");

test("prediction uses earlier public actions, stays on L3 on ties and ignores hidden refills",async()=>{
  const b = sim.createSimulation(2,317), c = evidence();
  assert.equal(predict(c,true),"L3");
  assert.equal(predict({seen:6,L3:2,L4:4},true),"L4");
  assert.equal(predict({seen:6,L3:2,L4:4},false),"L3");
  const move = await opponentId("L4",b);
  const predicted = await opponentId("L3",b);
  await observe(c,b,move);
  assert.equal(c.L4,1);
  assert.equal(c.correct,Number(move===predicted));
  const d = evidence();
  for (const deck of Object.values(b.decks)) deck.reverse();
  await observe(d,b,move);
  assert.deepEqual(c,d);
  sim.applyGameAction(b,move);
  assert.equal(sim.enumerateActions(b).length,1);
  await observe(c,b,"end");
  assert.deepEqual(c,d);
});

test("same slate, original on ties including losses, otherwise first winning action",()=>{
  const opts = [{id:"a",winner:0},{id:"b",winner:0},{id:"c",winner:1}];
  assert.equal(select(opts,"b",0),"b");
  assert.equal(select(opts,"c",0),"a");
  assert.equal(select(opts.slice(0,2),"b",1),"b");
  assert.throws(()=>select(opts,"missing",1));
});

test("cache distinguishes reply policy, own continuation and actual path",async()=>{
  const b = sim.createSimulation(2,317);
  Object.values(b.decks).forEach(d=>d.length=0);
  Object.values(b.market.slotsByLevel).forEach(d=>d.fill(null));
  b.tokenPool.fill(0);
  b.currentPlayerIndex = 1;
  b.endTriggered = true;
  b.endTriggerTurn = b.turn;
  const cache = makeCache();
  for (const arm of Object.values(arms)) {
    const reply = arm.adapt ? "L4" : "L3";
    const i = await cache.get(b,[],arm.self,reply);
    assert.equal(i,await cache.get(b,[],arm.self,reply));
    assert.equal(cache.forecasts[i].options[0].winner,0);
  }
  assert.equal(cache.forecasts.length,4);
  assert.equal(await cache.get(b,["end"],"L3","L4"),4);
});

const fake = (lift=true)=>["L3","L4"].flatMap(opponent=>[1,2,3].flatMap(seed=>[0,1].map(seat=>{
  const loss = {winner:1-seat},win = {winner:seat};
  return {opponent,seed,seat,missing:false,results:{legacy:loss,once:loss,frozen:loss,
    history:{...(lift?win:loss),choices:[]},joint:{...(lift?win:loss),choices:[]},self:{...loss,choices:[]}}};
})));
test("selection gates, clustered pairs, no-trigger denominator and conditional stop",()=>{
  const rows = fake();
  const d = development(rows);
  assert.equal(d.pooled[0].gain.seeds,3);
  assert.equal(d.selected,"history");
  const p = protocol(false);
  p.summarize("development",fake(false));
  assert.ok(p.stopAfter("replication"));
  const set = rows.map(r=>({...r,selected:d.selected}));
  set[0].missing = true;
  set[0].unchanged = 0;
  const t = evaluate(set,d.selected);
  assert.equal(t.missing,1);
  assert.equal(t.comparisons.at(-1).pairs,12);
  assert.equal(t.comparisons.at(-1).rescued,11);
  assert.throws(()=>evaluate(set,"joint"));
  const full = summary("complete","",rows,12,{development:d,replication:t,transfer:t},false);
  assert.doesNotMatch(full,/NaN|undefined/);
  assert.match(full,/两个独立对手面板均达到/);
  assert.match(summary("complete","",rows,12,{development:development(fake(false)),
    replication:evaluate(fake(false).map(r=>({...r,selected:null})),null)},false),/无候选通过/);
});

test("distinct validation schedules rotate both seats",()=>{
  const jobs = fresh(false);
  assert.equal(jobs.length,256);
  const seeds = new Set(jobs.map(j=>j.seed));
  assert.equal(seeds.size,128);
  for (const seed of seeds) assert.deepEqual(jobs.filter(j=>j.seed===seed).map(j=>j.seat),[0,1]);
});

const archive = path.join(root,"offline-results","l6-routes-v1","RETURN.tar.gz");
test("tiny archived and new games resume and replay, including the unseen opponent",
  {skip:!fs.existsSync(archive)},async t=>{
    const out = fs.mkdtempSync(path.join(os.tmpdir(),"continuation-"));
    t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
    const run = (...args)=>execFileSync(process.execPath,[require.resolve("../training/l6-continuation/run.cjs"),
      "--smoke","--workers","2","--out",out,...args]);
    const read = n=>fs.readFileSync(path.join(out,"handoff",n));
    run("--max-jobs","2");
    const checkpoint = fs.readFileSync(path.join(out,"checkpoints","0.json"));
    assert.equal(JSON.parse(read("RESULTS.json")).status,"paused");
    run();
    assert.deepEqual(fs.readFileSync(path.join(out,"checkpoints","0.json")),checkpoint);
    const result = JSON.parse(read("RESULTS.json"));
    assert.deepEqual([result.status,result.profile,result.completed],["complete","smoke",4]);
    assert.ok(fs.existsSync(path.join(out,"RETURN.tar.gz")));
    const rows = gunzipSync(read("POSITIONS.jsonl.gz")).toString().trimEnd().split("\n").map(JSON.parse);
    for (const row of rows) {
      const b = sim.createSimulation(2,row.seed);
      for (const id of row.prefix) sim.applyGameAction(b,id);
      assert.equal(hash(JSON.stringify(b)),row.fingerprint);
      if (row.missing) {
        assert.ok(b.victoryResolved);
        assert.equal(sim.rankPlayers(b)[0].index,row.unchanged);
        continue;
      }
      if (row.split==="development") {
        const reply = predict(row.counts,true);
        const first = row.forecasts[row.results.history.choices[0].ref];
        assert.equal(first.reply,reply);
        assert.ok(first.archive);
        const direct = await forecast(b,"R4+",reply);
        assert.deepEqual(first.options,direct.options.map(l=>({id:l.id,winner:l.winner,length:l.moves.length})));
      } else {
        assert.equal(row.selected,"joint");
        assert.ok(row.forecasts.every(l=>!l.archive && ["L3","L4"].includes(l.reply)));
      }
      for (const l of Object.values(row.results)) {
        const g = structuredClone(b);
        for (const id of l.moves) sim.applyGameAction(g,id);
        assert.ok(g.victoryResolved);
        assert.equal(sim.rankPlayers(g)[0].index,l.winner);
      }
    }
  });
