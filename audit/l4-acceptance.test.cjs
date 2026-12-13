const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {execFileSync} = require("node:child_process");
const sim = require("../game.simulation.cjs");
const cards = require("../cards.json");
const {models,l4,validate} = require("../training/l4-acceptance/game.cjs");
const {createL4Candidate,l4RemainingCards,l4VisibleGain,l4EndOfTurn} = require("../training/l4-acceptance/candidate.js");
const {schedule,adjacentSchedule,checkSeeds,report,summary} = require("../training/l4-acceptance/protocol.cjs");

test("published L3, paired L4 and four-seat network remain distinct and hidden-order invariant",async()=>{
  const paired = sim.createOwnPairScorer(models.pair,models.base);
  const four = sim.createCapacityScorer(models.capacity.network,models.base,models.pair,Infinity);
  const published = sim.createGameScorer(sim.publishedModelPaths,file=>require("../"+file));
  for (const n of [2,3,4]) {
    const b = sim.createSimulation(n,817258);
    const before = JSON.stringify(b), {input} = sim.prepareDecision(b,3);
    const own = l4(input,{interference:false}), scores = l4(input);
    assert.equal(JSON.stringify(await published(input)),JSON.stringify(scores));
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

test("runtime L4 matches the frozen policy through complete games at every table size", async()=>{
  for (const n of [2,3,4]) {
    const board = sim.createSimulation(n,817258);
    const levels = Array(n).fill(2);
    levels[n-1] = 3;
    let checks = 0;
    const result = await sim.runSimulation(board,{levels,maxActions:600,onDecision(input,decision) {
      assert.equal(decision.reason,"scored");
      if (input.difficulty!==3) return;
      const expected = l4(input).reduce((a,b)=>a.value>=b.value?a:b);
      assert.equal(decision.action.id,expected.id);
      checks++;
    }});
    assert.equal(result.reason,"terminal");
    assert.ok(checks>0);
  }
});

test("invalid L4 assets fall back legally, then retry and cache the shared policy",async()=>{
  const {input} = sim.prepareDecision(sim.createSimulation(4,817258),3);
  let attempts = 0;
  const published = sim.createGameScorer(sim.publishedModelPaths,file=>{
    if (file===sim.publishedModelPaths[3].threat && ++attempts===1) return {...models.threat,weights:[]};
    return require("../"+file);
  });
  const fallback = await sim.decideGameAction(input,published);
  assert.equal(fallback.reason,"policy-error");
  assert.equal(fallback.action.id,input.actions[0].id);
  const scores = await Promise.all([published(input),published(input)]);
  assert.equal(attempts,2);
  for (const s of scores) assert.equal(JSON.stringify(s),JSON.stringify(l4(input)));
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
  const board = sim.createSimulation(2,83820);
  const card = board.market.slotsByLevel[1][1];
  card.cost = [{ball_color:0,number:1}];
  card.point = 2;
  board.players[1].tokens[0] = 1;
  const input = sim.prepareDecision(board,3).input;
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
  assert.deepEqual([change.baseGain,change.selectedGain],[2,0]);
  assert.deepEqual([change.baseEndGain,change.selectedEndGain],[2,0]);
  assert.equal(change.refillCases,2*board.decks.lv1.length);
  assert.equal(scores[1].value,2);
  assert.equal(values.length,2*board.decks.lv1.length);
  for (const slot of [0,1]) {
    assert.deepEqual(values.filter(([seat,s])=>seat===1 && slot===s).map(v=>v[2]).sort(),
      Array.from(board.decks.lv1,c=>c.id).sort());
  }
  board.players[1].reserved.push({...card,id:"equivalent"});
  const protectedInput = sim.prepareDecision(board,3).input;
  assert.deepEqual(score(protectedInput),score(protectedInput,{interference:false}));
  unique = true;
  values.length = 0;
  assert.deepEqual(score(input),score(input,{interference:false}));
  assert.equal(values.length,0);
  assert.equal(JSON.stringify(input),before);
});

test("reserving a card already taken by the actor's own evolution gives no extra denial",()=>{
  const b = sim.createSimulation(2,83820);
  const card = b.market.slotsByLevel[1][1];
  card.cost = [{ball_color:0,number:1}];
  card.point = 2;
  b.players[1].tokens[0] = 1;
  b.players[0].hand = [{id:"base",name:"base",point:0,
    evolution:{name:card.name,cost:{ball_color:0,number:0}}}];
  const input = sim.prepareDecision(b,3).input;
  const api = {...sim,createOwnPairScorer:()=>i=>i.actions.map(a=>({id:a.id,value:
    i.observation.perTurn.primaryAction ? Number(a.type==="evolve") :
      Number(a.type==="reserve" && a.level===1 && a.slot<2)})),
    threatFeatures:board=>[Number(board.history?.[0]?.slot===0)],
    valueProbability:(weights,x)=>x[0]};
  const score = createL4Candidate(api,models,cards);
  let e;
  const before = JSON.stringify(b);
  assert.deepEqual(score(input,{trace:event=>e=event}),score(input,{interference:false}));
  assert.deepEqual([e.baseGain,e.selectedGain,e.baseEndGain,e.selectedEndGain],[2,0,0,0]);
  assert.match(e.baseContinuation[0],/^evolve:market:/);
  assert.match(e.selectedContinuation[0],/^evolve:reserved:/);
  assert.equal(e.selectedId,e.baseId);
  assert.equal(JSON.stringify(b),before);
});

test("turn projection handles excess returns and stops on handoff or terminal",()=>{
  const b = sim.createSimulation(2,83823);
  b.players[0].tokens = [3,2,2,2,2,0];
  b.perTurn = {primaryAction:"take3",evolved:true};
  const board = sim.publicCounterfactualBoard(sim.prepareDecision(b,3).input);
  const copy = sim.simulateGameAction(board,"end");
  const tied = input=>input.actions.map(a=>({id:a.id,value:0}));
  const path = l4EndOfTurn(sim,copy,0,tied);
  assert.deepEqual(path,["return:1,0,0,0,0,0","end"]);
  assert.equal(copy.currentPlayerIndex,1);
  assert.deepEqual(l4EndOfTurn(sim,copy,0,tied),[]);
  copy.endTriggered = true;
  copy.endTriggerTurn = copy.turn;
  copy.perTurn = {primaryAction:"buy",evolved:true};
  assert.deepEqual(l4EndOfTurn(sim,copy,1,tied),["end"]);
  assert.ok(copy.victoryResolved);
  assert.deepEqual(l4EndOfTurn(sim,copy,1,tied),[]);
});

test("identical refill probabilities remain tied across different pool sizes",()=>{
  const b = sim.createSimulation(2,83822);
  const base = b.market.slotsByLevel[2][0];
  base.cost = [{ball_color:0,number:1}];
  base.point = 2;
  b.players[1].tokens[0] = 1;
  b.history = [...b.decks.lv1.slice(10),...b.decks.lv2.slice(20)].map(c=>({revealedCardId:c.id}));
  const {input} = sim.prepareDecision(b,3);
  const api = {...sim,createOwnPairScorer:()=>i=>i.actions.map(a=>({id:a.id,
    value:Number(a.type==="reserve" && a.slot===0 && a.level<=2)})),
    valueProbability:()=>0.3732500623158963};
  const score = createL4Candidate(api,models,cards);
  let event;
  assert.deepEqual(score(input,{trace:e=>event=e}),score(input,{interference:false}));
  assert.equal(event.refillCases,30);
  assert.equal(event.baseAfter,event.after);
  assert.equal(event.selectedId,event.baseId);
});

test("visible opportunity uses net evolution points and respects the last round",()=>{
  const board = sim.createSimulation(3,83824);
  const player = board.players[0];
  player.hand = [{id:"base",name:"base",point:2,evolution:{name:"next",cost:{ball_color:0,number:0}}}];
  player.reserved = [{id:"evolved",name:"next",point:5,cost:[{ball_color:1,number:2}]}];
  board.currentPlayerIndex = 1;
  assert.equal(l4VisibleGain(sim,board,0),3);
  board.endTriggered = true;
  assert.equal(l4VisibleGain(sim,board,0),0);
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
test("archived v3 verdict still requires both point estimates and the own risk floor",()=>{
  const stage = schedule(false);
  const rows = stage.jobs.map(job=>{
    const alt = (job.seat+1)%job.n;
    const line = winner=>({winner,moves:[1],ms:[1],ties:0,refillDecisions:0,changes:[]});
    const on = line(job.seat), off = job.split==="interference"?line(alt):null;
    if (off) on.changes.push({target:alt});
    return {job,on,off,peakRssKiB:1};
  });
  const result = ()=>report(stage,rows);
  const gate = ()=>report(stage,rows.slice(0,576));
  assert.equal(gate().status,"paused");
  assert.equal(gate().quality,"NOT RUN");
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
  assert.equal(gate().interference.passed,false);
  assert.equal(gate().status,"complete");
  assert.equal(gate().quality,"FAIL");
  assert.equal(gate().games,1152);
  assert.equal(gate().adjacent,undefined);
  assert.match(summary(gate()),/跳过相邻/);
  assert.throws(result,/before gate/);
  const paired = rows.filter(r=>r.off && r.job.n===2);
  for (const [i,r] of paired.entries()) {
    const rival = 1-r.job.seat;
    r.on.changes.push({target:rival});
    if (i<66) r.off.winner = rival;
    else r.on.winner = rival;
  }
  const risk = gate().interference;
  assert.ok(risk.target.mean<0 && risk.own.mean>0 && risk.own.ci95[0]<-.03);
  assert.equal(risk.passed,false);
  assert.equal(report(stage,rows.slice(1,576)).quality,"NOT RUN");
  assert.throws(()=>report(stage,rows.slice(1)),/before gate/);
  assert.throws(()=>report(stage,[rows[0],rows[0]]));
});

test("frozen v3 uses only new rotations, with both paired point estimates diagnostic",()=>{
  const stage = adjacentSchedule(false);
  const {jobs,config} = stage;
  assert.equal(checkSeeds(config).shuffles,128);
  assert.equal(jobs.length,1152);
  assert.ok(jobs.every(j=>j.split==="adjacent"));
  for (const seed of config.seeds.adjacent) for (const n of [2,3,4]) {
    assert.deepEqual(jobs.filter(j=>j.seed===seed && j.n===n).map(j=>j.seat),Array.from({length:n},(_,i)=>i));
  }
  const rows = jobs.map(job=>({job,off:null,peakRssKiB:1,
    on:{winner:job.seat,ms:[1],moves:[1],refillDecisions:0}}));
  const partial = report(stage,rows.slice(1));
  assert.equal(partial.status,"paused");
  assert.equal(partial.quality,"NOT RUN");
  assert.equal(partial.adjacent,undefined);
  const r = report(stage,rows);
  assert.equal(r.games,1152);
  assert.equal(r.quality,"PASS");
  assert.equal(r.interference.originalPassed,false);
  assert.equal(r.interference.passed,true);
  assert.ok(r.interference.own.mean<0 && r.interference.target.mean>0);
  assert.match(summary(r),/原裁定 FAIL/);
  assert.doesNotMatch(summary(r),/undefined|NaN/);
  const risk = structuredClone(stage);
  risk.config.reference.interference.own.ci95[0] = -.03;
  assert.equal(report(risk,[]).interference.passed,true);
  risk.config.reference.interference.own.ci95[0] = -.030001;
  assert.equal(report(risk,[]).quality,"FAIL");
  assert.throws(()=>report(risk,rows),/before gate/);
  for (const n of [2,3,4]) {
    const group = rows.filter(r=>r.job.n===n);
    for (const row of group) row.on.winner = (row.job.seat+1)%n;
    assert.equal(report(stage,rows).quality,"FAIL");
    for (const row of group) row.on.winner = row.job.seat;
  }
});

test("tiny adjacent run resumes, verifies all three table sizes and rejects damaged evidence",t=>{
  const out = fs.mkdtempSync(path.join(os.tmpdir(),"l4-accept-"));
  t.after(()=>fs.rmSync(out,{force:true,recursive:true}));
  const cli = (...args)=>execFileSync(process.execPath,[require.resolve("../training/l4-acceptance/run.cjs"),
    "--smoke","--out",out,...args],{encoding:"utf8",stdio:"pipe",timeout:120000});
  const read = file=>JSON.parse(fs.readFileSync(path.join(out,file)));
  assert.match(cli("--max-jobs","1","--workers","1"),/paused 1 NOT RUN/);
  assert.match(cli("--workers","2"),/complete 3 NOT RUN/);
  assert.match(cli("--verify"),/complete 3 NOT RUN/);
  const r = read("handoff/RESULTS.json");
  assert.equal(r.games,3);
  assert.equal(r.quality,"NOT RUN");
  const saved = read("checkpoints/0.json"), job = adjacentSchedule(true).jobs[0];
  validate(saved.row,job);
  assert.equal(saved.row.off,null);
  saved.row.on.winner = 1-saved.row.on.winner;
  assert.throws(()=>validate(saved.row,job));
  fs.writeFileSync(path.join(out,"checkpoints/0.json"),JSON.stringify(saved));
  assert.throws(()=>cli("--workers","1"),/损坏的断点/);
});
