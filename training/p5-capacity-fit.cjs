const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const sim = require("../game.simulation.cjs");
const {randomSource} = require("./random-legal.cjs");
const {readSplit,dir,hash} = require("./p5-capacity-data.cjs");

const label = r => Number(r.seat===r.otherWinner)-Number(r.seat===r.baseWinner);
const mean = values => values.reduce((a,b) => a+b,0)/values.length;

function normalization(rows) {
  const all=rows.flatMap(r => [r.first,r.other]);
  const center=all[0].map((_,i) => mean(all.map(x => x[i])));
  const scale=center.map((v,i) => Math.sqrt(mean(all.map(x => (x[i]-v)**2))) || 1);
  return {mean:center,scale};
}

// Optimize squared error in u(alternative) - u(incumbent) against the paired terminal label.
function fit(rows,validation,kind,target = label) {
  const norm=normalization(rows);
  const dim=norm.mean.length, width=8;
  const random=randomSource(791);
  const initialize=randomSource(1987);
  const size=kind==="linear" ? dim : width*(dim+2);
  const params=Float64Array.from({length:size},() => kind==="linear" ? 0 : (initialize()-0.5)/Math.sqrt(dim));
  const m=new Float64Array(size), v=new Float64Array(size);
  const normalize=x => x.map((a,i) => Math.max(-6,Math.min(6,(a-norm.mean[i])/norm.scale[i])));
  const encode=r => ({a:normalize(r.other),b:normalize(r.first),y:target(r)});
  const train=rows.map(encode), valid=validation.map(encode);
  function forward(x) {
    if (kind==="linear") return {value:x.reduce((s,a,i) => s+a*params[i],0)};
    const h=[];
    let value=0;
    for (let j=0;j<width;j++) {
      const start=j*(dim+2);
      const unit=Math.tanh(x.reduce((s,a,i) => s+a*params[start+i],params[start+dim]));
      h.push(unit);
      value+=unit*params[start+dim+1];
    }
    return {value,h};
  }
  function accumulate(g,x,out,error) {
    if (kind==="linear") {
      for (let i=0;i<dim;i++) g[i]+=error*x[i];
      return;
    }
    for (let j=0;j<width;j++) {
      const start=j*(dim+2), unit=out.h[j];
      const dz=error*params[start+dim+1]*(1-unit*unit);
      for (let i=0;i<dim;i++) g[start+i]+=dz*x[i];
      g[start+dim]+=dz;
      g[start+dim+1]+=error*unit;
    }
  }
  let bestLoss=Infinity, bestEpoch, best, step=0;
  const curve=[];
  for (let epoch=1;epoch<=50;epoch++) {
    for (let i=train.length-1;i>0;i--) {
      const j=Math.floor(random()*(i+1));
      [train[i],train[j]]=[train[j],train[i]];
    }
    for (let start=0;start<train.length;start+=32) {
      const batch=train.slice(start,start+32);
      const g=new Float64Array(size);
      for (const {a,b,y} of batch) {
        const fa=forward(a), fb=forward(b);
        const error=(fa.value-fb.value-y)/batch.length;
        accumulate(g,a,fa,error);
        accumulate(g,b,fb,-error);
      }
      step++;
      for (let i=0;i<size;i++) {
        const grad=g[i]+0.002*params[i];
        m[i]=0.9*m[i]+0.1*grad;
        v[i]=0.999*v[i]+0.001*grad**2;
        params[i]-=0.003*(m[i]/(1-0.9**step))/(Math.sqrt(v[i]/(1-0.999**step))+1e-8);
      }
    }
    const loss=mean(valid.map(({a,b,y}) => (forward(a).value-forward(b).value-y)**2));
    curve.push(loss);
    if (loss<bestLoss) {bestLoss=loss;bestEpoch=epoch;best=Array.from(params);}
  }
  const model={kind,...norm};
  if (kind==="linear") model.weights=best;
  else {
    const offsets=Array.from({length:width},(_,i) => i*(dim+2));
    model.hidden=offsets.map(s => best.slice(s,s+dim));
    model.bias=offsets.map(s => best[s+dim]);
    model.output=offsets.map(s => best[s+dim+1]);
  }
  const inferenceLoss=mean(validation.map(r =>
    (sim.capacityUtility(model,r.other)-sim.capacityUtility(model,r.first)-target(r))**2));
  assert.ok(Math.abs(inferenceLoss-bestLoss)<1e-10);
  return {model,report:{size,bestEpoch,bestLoss,curve}};
}

function describe(rows) {
  const byGroup={};
  for (const r of rows) {
    const band=r.rank<=3 ? "inside" : r.rank<=6 ? "4-6" : "7+";
    const scope=r.rank<=3 ? "top3" : "outside";
    for (const key of [String(r.n),r.n+"/"+scope,r.n+"/"+band,r.n+"/"+scope+"/stage/"+r.stage,
      r.n+"/"+scope+"/action/"+r.otherId.split(":")[0]]) {
      const g=byGroup[key]??={pairs:0,gained:0,lost:0,winDecks:new Set(),lossDecks:new Set()};
      g.pairs++;
      g.gained+=Number(label(r)>0);
      g.lost+=Number(label(r)<0);
      if (label(r)>0) g.winDecks.add(r.seed);
      if (label(r)<0) g.lossDecks.add(r.seed);
    }
  }
  for (const g of Object.values(byGroup)) {
    g.winDecks=g.winDecks.size;
    g.lossDecks=g.lossDecks.size;
  }
  return byGroup;
}

function main() {
  const train=readSplit("train"),validation=readSplit("validation"),probe=readSplit("probe");
  const models={features:sim.capacityFeatures,linear:{},network:{}};
  const report={coverage:describe(probe),fits:{}};
  for (const n of [2,3,4]) {
    for (const kind of ["linear","network"]) {
      const {model,report:stats}=fit(train.filter(r => r.n===n),validation.filter(r => r.n===n),kind);
      models[kind][n]=model;
      const rows=probe.filter(r => r.n===n);
      const mse=mean(rows.map(r => (sim.capacityUtility(model,r.other)-sim.capacityUtility(model,r.first)-label(r))**2));
      report.fits[n+"/"+kind]={...stats,probeMSE:mse,zeroGainMSE:mean(rows.map(r => label(r)**2))};
    }
  }
  report.modelHash=hash(models);
  fs.writeFileSync(path.join(dir,"models.json"),JSON.stringify(models,null,2)+"\n");
  fs.writeFileSync(path.join(dir,"fit.json"),JSON.stringify(report,null,2)+"\n");
  console.log("Frozen capacity comparison",report.modelHash);
}
if (require.main===module) main();
module.exports = {fit};
