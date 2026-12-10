const {randomSource} = require("../random-legal.cjs");
const {methods} = require("./position.cjs");
const avg = values => values.reduce((a,b) => a+b,0)/values.length;

// Each observation is one whole position. Resample its parent shuffle together with all seats and worlds.
function estimate(rows,measure) {
  const grouped=new Map();
  for (const r of rows) {
    const value=measure(r);
    if (value==null) continue;
    const g=grouped.get(r.seed) || {sum:0,count:0};
    g.sum+=value; g.count++;
    grouped.set(r.seed,g);
  }
  const groups=[...grouped.values()];
  if (!groups.length) return null;
  const sum=groups.reduce((s,g)=>s+g.sum,0), positions=groups.reduce((s,g)=>s+g.count,0);
  const result={positions,seeds:groups.length,mean:sum/positions,ci95:null};
  if (groups.length<2) return result;
  const random=randomSource(317), means=[];
  for (let b=0;b<5000;b++) {
    let net=0,count=0;
    for (let j=0;j<groups.length;j++) {
      const g=groups[Math.floor(random()*groups.length)];
      net+=g.sum; count+=g.count;
    }
    means.push(net/count);
  }
  means.sort((a,b)=>a-b);
  result.ci95=[means[124],means[4874]];
  return result;
}

function describe(rows) {
  if (!rows.length) return null;
  function wins(r,name,original=false) {
    const i=r.choices[name];
    if (original) return Number(r.original[r.actualIndices.indexOf(i)][0]===r.seat);
    const col=r.indices.indexOf(i);
    return r.validation.reduce((s,w)=>s+Number(w[col][0]===r.seat),0);
  }
  function contrast(a,b) {
    const result=estimate(rows,r=>(wins(r,a)-wins(r,b))/r.validation.length);
    result.netWins=rows.reduce((s,r)=>s+wins(r,a)-wins(r,b),0);
    result.pairs=rows.reduce((s,r)=>s+r.validation.length,0);
    result.original=estimate(rows,r=>wins(r,a,true)-wins(r,b,true));
    result.original.netWins=rows.reduce((s,r)=>s+wins(r,a,true)-wins(r,b,true),0);
    result.sampleMinusOriginal=estimate(rows,r=>(wins(r,a)-wins(r,b))/r.validation.length-wins(r,a,true)+wins(r,b,true));
    return result;
  }
  const gain={},restrictionLoss={},calibration={},trueOrder={},controlled={};
  for (const name of Object.keys(rows[0].choices)) gain[name]=contrast(name,"reference");
  for (const name of Object.keys(rows[0].scopes)) restrictionLoss[name]=contrast("all",name);
  for (const [a,b] of [["l4d10","l3d10"],["l4d20","l3d20"],["l3d20","l3d10"],["l4d20","l4d10"],["terminal","l4d20"],["terminal","l4d10"]]) {
    controlled[a+"-"+b]=contrast(a,b);
  }
  for (const name of methods) {
    function error(r,squared) {
      return avg(r.scores.map((world,w)=>avg(world.map((s,i)=>{
        const delta=s[name]-Number(r.selection[w][r.scopes.l6[i]][0]===r.seat);
        return squared ? delta*delta : delta;
      }))));
    }
    calibration[name]={brier:estimate(rows,r=>error(r,true)),bias:estimate(rows,r=>error(r,false))};
  }
  for (const name of [...methods,"terminal"]) trueOrder[name]=estimate(rows,r=>
    Number(r.original[r.actualIndices.indexOf(r.actualChoices[name])][0]===r.seat)-wins(r,"reference",true));
  const sampling={};
  for (const tier of ["lv1","lv2","lv3","rare","legend"]) {
    sampling[tier]={sampleMinusExpected:estimate(rows,r=>{
      const t=r.deckStats[tier]; return t ? t.sampled/t.draws-t.expected : null;
    }),sourceMinusExpected:estimate(rows,r=>{
      const t=r.deckStats[tier]; return t ? t.actual-t.expected : null;
    })};
  }
  const priorOracle={};
  for (const key of Object.keys(rows[0].priorGaps)) {
    priorOracle[key]={
      sampled:estimate(rows,r=>r.priorGaps[key].sampled),
      source:estimate(rows,r=>r.priorGaps[key].source),
      difference:estimate(rows,r=>r.priorGaps[key].sampled-r.priorGaps[key].source)
    };
  }
  return {gain,restrictionLoss,controlled,calibration,trueOrder,sampling,priorOracle};
}
function summarize(rows) {
  const result={};
  for (const n of [2,3,4]) {
    const table=rows.filter(r=>r.n===n);
    if (table.length) result[n]=Object.fromEntries(["all","opening","middle","late"].map((stage,i)=>
      [stage,describe(i===0 ? table : table.filter(r=>r.phase===i-1))]));
  }
  return result;
}
module.exports={summarize,estimate};
