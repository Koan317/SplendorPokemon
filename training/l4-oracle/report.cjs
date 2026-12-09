const assert = require("node:assert/strict");
const {interval} = require("../../audit/seed-interval.cjs");
const {policies,choose} = require("./position.cjs");

function verify(row,job) {
  assert.deepEqual(row.job,job);
  const {ids,anchor,search,chosen,evalIndices,validation} = row;
  assert.ok(ids.length > 1 && new Set(ids).size === ids.length && Number.isInteger(anchor) && ids[anchor]);
  assert.deepEqual([...row.referenceRanks].sort((a,b) => a-b),ids.map((_,i) => i+1));
  assert.equal(row.referenceRanks[anchor],1);
  assert.deepEqual(Object.keys(chosen),job.rules);
  assert.deepEqual(evalIndices,[...new Set([anchor,...Object.values(chosen)])]);
  function grid(records,height,width) {
    assert.equal(records.length,height);
    for (const world of records) {
      assert.equal(world.length,width);
      for (const [winner,steps] of world) {
        assert.ok(Number.isInteger(winner) && winner>=0 && winner<job.n);
        assert.ok(Number.isInteger(steps) && steps>row.step && steps<=600);
      }
    }
  }
  grid(search,job.worlds,ids.length);
  grid(validation,job.checkWorlds,evalIndices.length);
  grid([row.original],1,evalIndices.length);
  for (const key of job.rules) assert.equal(chosen[key],choose(search,job.seat,anchor,policies[key]));
}

function count(row,key,original = false) {
  const i = row.evalIndices.indexOf(row.chosen[key]);
  let gained=0,lost=0,before=0,after=0;
  const worlds = original ? [row.original] : row.validation;
  for (const world of worlds) {
    const b = world[0][0] === row.job.seat, a = world[i][0] === row.job.seat;
    gained += Number(a && !b);
    lost += Number(b && !a);
    before += Number(b);
    after += Number(a);
  }
  return {gained,lost,before,after,pairs:worlds.length};
}

function selectRules(rows,keys,keep) {
  return keys.map(key => ({key,net:rows.reduce((sum,r) => {
    const c = count(r,key);
    return sum+c.gained-c.lost;
  },0)})).sort((a,b) => b.net-a.net).slice(0,keep).map(r => r.key);
}

function describe(rows,key) {
  const bySeed = new Map(), bySeat = {}, total = {gained:0,lost:0,before:0,after:0,pairs:0};
  let changes=0, outsideThree=0;
  for (const row of rows) {
    const c = count(row,key), {seed,seat} = row.job;
    const s = bySeed.get(seed) || {net:0,pairs:0,optimism:0,positions:0,sourceNet:0};
    const original = count(row,key,true);
    s.sourceNet += original.gained-original.lost;
    s.net += c.gained-c.lost;
    s.pairs += c.pairs;
    const wins = row.ids.map((_,i) => row.search.filter(world => world[i][0] === seat).length);
    s.optimism += (Math.max(...wins)-wins[row.anchor])/row.search.length;
    s.positions++;
    bySeed.set(seed,s);
    for (const k of Object.keys(total)) total[k] += c[k];
    const bucket = bySeat[seat] ||= {net:0,pairs:0};
    bucket.net += c.gained-c.lost;
    bucket.pairs += c.pairs;
    changes += Number(row.chosen[key] !== row.anchor);
    outsideThree += Number(row.referenceRanks[row.chosen[key]]>3);
  }
  const groups = [...bySeed.values()];
  const optimistic = groups.map(s => s.optimism/s.positions);
  const searchMaxGain = optimistic.reduce((a,b) => a+b,0)/groups.length;
  return {...total,positions:rows.length,seeds:groups.length,rule:key,changes,outsideThree,bySeat,
    original:{net:groups.reduce((sum,s) => sum+s.sourceNet,0),positions:rows.length,
      ci95:interval(groups.map(s => s.sourceNet/s.positions))},
    gain:(total.after-total.before)/total.pairs,ci95:interval(groups.map(s => s.net/s.pairs)),
    searchMaxGain,searchMaxCI95:interval(optimistic),
    localUpper95:Math.min(1,searchMaxGain+Math.sqrt(Math.log(20)/(2*groups.length)))};
}

function actionStats(row) {
  // Pointwise Wilson intervals for the rollout win rate of each action; selection uses separate worlds.
  return row.ids.map((_,i) => {
    const n = row.search.length, k = row.search.filter(world => world[i][0] === row.job.seat).length;
    const p = k/n, z2 = 1.96**2, d = 1+z2/n;
    const center = (p+z2/(2*n))/d, half = 1.96*Math.sqrt(p*(1-p)/n+z2/(4*n*n))/d;
    return {wins:k,rate:p,ci95:[Math.max(0,center-half),Math.min(1,center+half)]};
  });
}
module.exports = {verify,selectRules,describe,actionStats};
