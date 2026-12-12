const assert = require("node:assert/strict");
const {isMainThread,parentPort} = require("node:worker_threads");
const sim = require("../../game.simulation.cjs");
const {hash} = require("../l4-oracle/protocol.cjs");
const {opponentId} = require("../shallow-rules/worker.cjs");
const {winner} = require("../l6-routes/replan.cjs");
const {frozen} = require("../l6-mcts/game.cjs");
const {cpuUs,fixed} = require("../l6-mcts/search.cjs");
const {evidence,observe,forecast} = require("../l6-continuation/policy.cjs");
const {replies,select,weights} = require("../l6-robust/policy.cjs");

const thresholds = {opening:0,middle:6,late:12};
const order = ["late","middle","opening"];
function armsFor(selected) {
  return selected ? [...new Set(["frozen","opening","late",selected,"fixed"])] :
    ["frozen",...order,"fixed"];
}

function enter(board,arm,active,smoke=false) {
  if (arm==="frozen") return false;
  assert.ok(Object.hasOwn(thresholds,arm));
  if (active) return true;
  const p = board.perTurn;
  if (p.primaryAction || p.evolved || p.returning) return false;
  return sim.rankPlayers(board)[0].trophies >= (smoke?17:thresholds[arm]);
}

function scheduleFor(arm,selected) {
  const key = arm==="fixed" ? (selected??"opening") : arm;
  return key==="strict" ? "late" : key;
}

// Batch 25 compares the SAME two actions on the SAME three terminal tables.
// The old risk winner already resolves all ties among superior alternatives.
function strictChoice(d,seat,baseline) {
  const w = weights(d.counts);
  function score(id) {
    const i = d.ids.indexOf(id);
    assert.ok(i>=0);
    return d.tables.reduce((s,t,j)=>s+w[j]*Number(Number(t.winners[i])===seat),0);
  }
  const best = score(d.id), old = score(baseline);
  assert.ok(best>=old);
  return {id:best>old?d.id:baseline,best,old};
}

// Store one legal list per position. Keep a digest over all forecast paths,
// lengths and terminal labels without retaining the simulated games in RAM.
async function measure(b,counts) {
  const start = performance.now(), cpu = cpuUs(), slates = [];
  for (const reply of replies) slates.push({self:"L3",reply,...await forecast(b,"L3",reply)});
  const id = select("risk",slates,b.currentPlayerIndex,counts);
  const us = cpuUs()-cpu, ms = performance.now()-start;
  const {options,original} = slates[0];
  const tables = slates.map(s=>({
    winners:s.options.map(x=>x.winner).join(""),
    lengths:s.options.map(x=>x.moves.length),
    digest:hash(JSON.stringify(s.options.map(x=>x.moves)))
  }));
  return {id,us,ms,original,counts:{...counts},ids:options.map(x=>x.id),tables};
}

function fromRecord(d,seat) {
  assert.equal(d.tables.length,3);
  const slates = d.tables.map((t,i)=>{
    assert.equal(t.winners.length,d.ids.length);
    assert.ok(/^[01]+$/.test(t.winners));
    assert.equal(t.lengths.length,d.ids.length);
    assert.ok(t.lengths.every(n=>n>0 && n<=600));
    return {self:"L3",reply:replies[i],original:d.original,
      options:d.ids.map((id,j)=>({id,winner:Number(t.winners[j])}))};
  });
  return select("risk",slates,seat,d.counts);
}

// Timer-only interface. The flat control cannot inspect any rollout value
// from the risk policy. Its RNG is independent of the actual deck seed.
function control(b,allowance,rng,visits) {
  const start = performance.now(), cpu = cpuUs();
  const d = fixed(b,allowance,rng,visits);
  return {id:d.id,us:cpuUs()-cpu,ms:performance.now()-start,allowance,rng,
    visits:d.stats.visits,actions:d.stats.actions,copies:d.stats.copies};
}

function makeStore(job,progress,opponentPolicy) {
  const records = [], ids = new Map(), frozenIds = new Map(), opponent = new Map();
  async function risk(b,moves,counts) {
    const key = JSON.stringify(moves);
    if (!ids.has(key)) {
      const d = await measure(b,counts);
      ids.set(key,records.length);
      records.push({...d,prefix:hash(key)});
      progress(d.tables.length*d.ids.length);
    }
    const ref = ids.get(key);
    assert.deepEqual(records[ref].counts,counts);
    return ref;
  }
  function baseline(b,moves) {
    const key = JSON.stringify(moves);
    if (!frozenIds.has(key)) {
      const t = performance.now(), cpu = cpuUs(), d = frozen(b);
      frozenIds.set(key,{id:d.id,us:cpuUs()-cpu,ms:performance.now()-t,
        actions:d.stats.actions,copies:d.stats.copies});
    }
    return frozenIds.get(key);
  }
  async function reply(b,moves) {
    const key = JSON.stringify(moves);
    if (!opponent.has(key)) opponent.set(key,opponentPolicy ?
      await opponentPolicy(b) : await opponentId(job.opponent,b));
    return opponent.get(key);
  }
  return {records,risk,baseline,reply};
}

async function play(job,arm,selected,store,smoke) {
  const b = sim.createSimulation(2,job.seed), counts = evidence();
  const schedule = scheduleFor(arm,selected), moves = [], choices = [];
  let active = false;
  while (!b.victoryResolved && moves.length<600) {
    const legal = sim.enumerateActions(b);
    let id = legal[0].id;
    if (legal.length>1) {
      if (b.currentPlayerIndex!==job.seat) {
        id = await store.reply(b,moves);
        await observe(counts,b,id);
      } else {
        const step = moves.length;
        active = enter(b,schedule,active,smoke);
        if (!active) {
          const d = store.baseline(b,moves);
          id = d.id;
          choices.push({step,method:"frozen",...d});
        } else {
          const ref = await store.risk(b,moves,counts);
          const d = store.records[ref];
          if (arm==="strict") {
            const base = store.baseline(b,moves);
            const pick = strictChoice(d,job.seat,base.id);
            id = pick.id;
            choices.push({step,method:"risk",ref,base,...pick});
          } else if (arm==="fixed") {
            const rng = (job.rng^Math.imul(step+1,0x9e3779b1))>>>0;
            const extra = selected==="strict" ? store.baseline(b,moves).us : 0;
            const flat = control(b,Math.max(1,d.us+extra),rng);
            id = flat.id;
            choices.push({step,method:"fixed",ref,...flat,...(selected==="strict"?{extra}:{})});
          } else {
            id = d.id;
            choices.push({step,method:"risk",ref,id});
          }
        }
      }
    }
    sim.applyGameAction(b,id);
    moves.push(id);
  }
  return {winner:winner(b),moves,choices};
}

async function check(row,smoke,arms=armsFor(row.selected)) {
  const {seed,seat,selected,records,results} = row;
  assert.deepEqual(Object.keys(results),arms);
  const seen = new Set();
  for (const [arm,line] of Object.entries(results)) {
    const b = sim.createSimulation(2,seed), counts = evidence();
    let active = false, i = 0;
    for (const [step,id] of line.moves.entries()) {
      if (b.currentPlayerIndex!==seat) await observe(counts,b,id);
      else {
        const legal = Array.from(sim.enumerateActions(b),a=>a.id);
        if (legal.length>1) {
          const c = line.choices[i++];
          active = enter(b,scheduleFor(arm,selected),active,smoke);
          assert.deepEqual([c.id,c.step,c.method],[id,step,!active?"frozen":arm==="fixed"?"fixed":"risk"]);
          if (active) {
            const d = records[c.ref];
            assert.equal(d.prefix,hash(JSON.stringify(line.moves.slice(0,step))));
            assert.deepEqual(d.counts,counts);
            assert.deepEqual(d.ids,legal);
            if (!seen.has(c.ref)) assert.equal(fromRecord(d,seat),d.id);
            seen.add(c.ref);
            if (arm==="strict") {
              assert.equal(c.base.id,frozen(b).id);
              const pick = strictChoice(d,seat,c.base.id);
              assert.deepEqual([id,c.best,c.old],[pick.id,pick.best,pick.old]);
            } else if (arm==="fixed") {
              const extra = selected==="strict" ? c.extra : 0;
              assert.ok(Number.isInteger(extra) && extra>=0);
              assert.equal(c.allowance,Math.max(1,d.us+extra));
              assert.equal(c.rng,(row.rng^Math.imul(step+1,0x9e3779b1))>>>0);
              assert.ok(c.visits>0 && c.visits===c.copies && c.actions>=c.visits);
            } else assert.equal(id,d.id);
          }
        }
      }
      sim.applyGameAction(b,id);
    }
    assert.equal(i,line.choices.length);
    assert.equal(winner(b),line.winner);
  }
  assert.equal(seen.size,records.length);
}

async function evaluate({job,selected,smoke},progress=()=>{},arms=armsFor(selected),opponentPolicy) {
  const start = performance.now(), store = makeStore(job,progress,opponentPolicy), results = {};
  for (const arm of arms) results[arm] = await play(job,arm,selected,store,smoke);
  const row = {...job,selected,results,records:store.records};
  await check(row,smoke,arms);
  return {...row,seconds:(performance.now()-start)/1000};
}

if (!isMainThread && require.main===module) parentPort.on("message",async task=>{
  try {
    const row = await evaluate(task,count=>parentPort.postMessage({count}));
    parentPort.postMessage({row});
  } catch (e) { parentPort.postMessage({error:e.stack}); }
});
module.exports = {enter,order,thresholds,armsFor,measure,control,fromRecord,evaluate,check,strictChoice};
