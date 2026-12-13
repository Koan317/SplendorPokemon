const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const sim = require("../game.simulation.cjs");
const cards = require("../cards.json");
const {models,l4,validate} = require("../training/l4-acceptance/game.cjs");
const {createL4Candidate,l4RemainingCards} = require("../training/l4-acceptance/candidate.js");
const {schedule,checkSeeds,report,summary} = require("../training/l4-acceptance/protocol.cjs");

test("published L3, paired L4 and four-seat network remain distinct and hidden-order invariant",async()=>{
  const paired = sim.createOwnPairScorer(models.pair,models.base);
  const four = sim.createCapacityScorer(models.capacity.network,models.base,models.pair,Infinity);
  assert.equal(sim.publishedModelPaths[3],undefined);
  for (const n of [2,3,4]) {
    const b = sim.createSimulation(n,817258);
    const before = JSON.stringify(b), {input} = sim.prepareDecision(b,3);
    const own = l4(input,{interference:false}), scores = l4(input);
    assert.deepEqual(own,(n===4?four:paired)(input));
    assert.deepEqual(Array.from(scores,r=>r.id),Array.from(input.actions,a=>a.id));
    assert.ok(scores.every(s=>Number.isFinite(s.value)));
    const best = (await sim.decideGameAction(input,l4)).action;
    assert.equal(own.find(s=>s.id===best.id).value,Math.max(...own.map(s=>s.value)));
    assert.equal(JSON.stringify(b),before);
    for (const deck of Object.values(b.decks)) deck.reverse();
    assert.deepEqual(l4(sim.prepareDecision(b,3).input),scores);
    assert.throws(()=>l4(sim.prepareDecision(b,2).input),/L4/);
  }
  assert.throws(()=>createL4Candidate(sim,{...models,threat:{...models.threat,weights:[]}},cards));
});

test("unknown pool excludes stacked, reserved, visible and previously revealed cards even on partial history",()=>{
  const card = id=>({id});
  const o = {players:[{hand:[{id:1,stackedCards:[card(2)]}],reserved:[card(3)]}],
    market:{1:[card(4),null]},history:[{revealedCardId:5,baseId:6,cardId:7}],historyComplete:false};
  const pool = l4RemainingCards({1:[1,2,3,4,5,6,7,8].map(card),2:[card(9)]},o);
  assert.deepEqual(pool,{1:[card(8)],2:[card(9)]});
  assert.deepEqual(l4RemainingCards(pool,{...o,history:[{revealedCardId:8}]})[1],[]);
});

test("market tie averages every possible refill for the same target, never sacrifices a unique best",()=>{
  const board = sim.createSimulation(2,83820), input = sim.prepareDecision(board,3).input;
  const before = JSON.stringify(input);
  let unique = false;
  const values = [], api = {...sim,
    createOwnPairScorer:()=>i=>i.actions.map((a,j)=>({id:a.id,value:(j===0 || (!unique && j===1)) ? .5 : .4})),
    threatFeatures(b,seat,ranked) {
      const a = b.history?.[0];
      if (a) {
        const card = b.market.slotsByLevel[a.level][a.slot];
        values.push([seat,a.slot,card.id]);
        return [a.slot===0?1:0];
      }
      return [0];
    },
    valueProbability:(weights,x)=>x[0]
  };
  const score = createL4Candidate(api,models,cards);
  let change;
  const scores = score(input,{trace:e=>change=e});
  assert.equal(change.baseId,input.actions[0].id);
  assert.equal(change.selectedId,input.actions[1].id);
  assert.equal(change.refillCases,2*board.decks.lv1.length);
  assert.equal(scores[1].value,2);
  assert.equal(values.length,2*board.decks.lv1.length);
  for (const slot of [0,1]) {
    assert.deepEqual(values.filter(([seat,s])=>seat===1 && slot===s).map(v=>v[2]).sort(),
      Array.from(board.decks.lv1,c=>c.id).sort());
  }
  unique = true;
  values.length = 0;
  assert.deepEqual(score(input),score(input,{interference:false}));
  assert.equal(values.length,0);
  assert.equal(JSON.stringify(input),before);
});

test("disjoint schedules, 128 full rotations, 64 matched rotations and no holdout leakage",()=>{
  const {jobs,config} = schedule(false);
  assert.equal(checkSeeds(config).shuffles,192);
  assert.equal(jobs.length,1728);
  assert.equal(jobs.reduce((s,j)=>s+(j.split==="interference"?2:1),0),2304);
  for (const [split,seeds] of Object.entries(config.seeds)) {
    assert.equal(seeds.length,split==="adjacent"?128:64);
    for (const seed of seeds) for (const n of [2,3,4]) {
      assert.deepEqual(jobs.filter(j=>j.seed===seed && j.n===n).map(j=>j.seat),Array.from({length:n},(_,i)=>i));
    }
  }
});

// All outcomes here are synthetic. Completely separate from the offline games.
test("every table must pass both gates, and target decrease alone cannot offset own risk",()=>{
  const stage = schedule(false);
  const rows = stage.jobs.map(job=>{
    const alt = (job.seat+1)%job.n;
    const line = winner=>({winner,moves:[1],ms:[1],ties:0,refillDecisions:0,changes:[]});
    const on = line(job.seat), off = job.split==="interference"?line(alt):null;
    if (off) on.changes.push({target:alt});
    return {job,on,off,peakRssKiB:1};
  });
  const result = ()=>report(stage,rows);
  assert.equal(result().quality,"PASS");
  assert.doesNotMatch(summary(result()),/undefined|NaN/);
  const two = rows.filter(r=>!r.off && r.job.n===2);
  for (const [i,r] of two.entries()) r.on.winner=i<154?r.job.seat:1-r.job.seat;
  assert.equal(result().adjacent[2].passed,true);
  two[153].on.winner=1-two[153].job.seat;
  assert.equal(result().quality,"FAIL");
  for (const r of rows.filter(r=>r.off)) {
    r.on.changes = [];
    r.off.winner = r.on.winner;
  }
  assert.equal(result().interference.passed,false);
  const paired = rows.filter(r=>r.off && r.job.n===2);
  for (const [i,r] of paired.entries()) {
    const rival = 1-r.job.seat;
    r.on.changes.push({target:rival});
    if (i<66) r.off.winner = rival;
    else r.on.winner = rival;
  }
  const risk = result().interference;
  assert.ok(risk.target.mean<0 && risk.own.mean>0 && risk.own.ci95[0]<-.03);
  assert.equal(risk.passed,false);
  assert.equal(report(stage,rows.slice(1)).quality,"NOT RUN");
  assert.throws(()=>report(stage,[rows[0],rows[0]]));
});

test("tiny offline run resumes, verifies both arms and rejects damaged evidence",t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"l4-accept-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const cli = (...args)=>execFileSync(process.execPath,[require.resolve("../training/l4-acceptance/run.cjs"),
    "--smoke","--out",out,...args],{encoding:"utf8",stdio:"pipe",timeout:120000});
  const read = file=>JSON.parse(fs.readFileSync(path.join(out,file)));
  assert.match(cli("--max-jobs","2","--workers","1"),/paused 2 NOT RUN/);
  assert.match(cli("--workers","2"),/complete 6 NOT RUN/);
  assert.match(cli("--verify"),/complete 6 NOT RUN/);
  const r = read("handoff/RESULTS.json");
  assert.equal(r.games,9);
  assert.equal(r.quality,"NOT RUN");
  const saved = read("checkpoints/3.json"), job = schedule(true).jobs[3];
  validate(saved.row,job);
  saved.row.off.winner = 1-saved.row.off.winner;
  assert.throws(()=>validate(saved.row,job));
  fs.writeFileSync(path.join(out,"checkpoints/3.json"),JSON.stringify(saved));
  assert.throws(()=>cli("--workers","1"),/损坏的断点/);
});
