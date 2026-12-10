const assert = require("node:assert/strict");
const {arms} = require("./encoder.cjs");
const {grade} = require("../l6-review/ledger.cjs");
const sigmoid = z => 1/(1+Math.exp(-z));
const vector = (x,groups) => groups.flatMap(k => x[k]);
function dot(a,b) {
  let sum = 0;
  for (let i=0;i<a.length;i++) sum += a[i]*b[i];
  return sum;
}
function predict(model,row) {
  return row.known ?? sigmoid(model.offset+dot(model.weights,vector(row.x,arms[model.arm])));
}
// Full-batch ridge logistic regression, deterministic and identical for all arms.
// Fit standardization on nonterminal training leaves and fold it into raw weights.
function train(arm,samples,ridge,epochs) {
  const rows = samples.filter(r => r.known===null).map(r => ({x:vector(r.x,arms[arm]),y:r.y}));
  assert.ok(rows.length && rows.every(r => r.x.every(Number.isFinite)));
  const d = rows[0].x.length, mean = Array(d).fill(0), scale = Array(d).fill(0);
  for (const {x} of rows) for (let j=0;j<d;j++) mean[j]+=x[j]/rows.length;
  for (const {x} of rows) for (let j=0;j<d;j++) scale[j]+=(x[j]-mean[j])**2/rows.length;
  for (let j=0;j<d;j++) scale[j]=Math.sqrt(scale[j]) || 1;
  for (const {x} of rows) for (let j=0;j<d;j++) x[j]=(x[j]-mean[j])/scale[j];
  const weights = Array(d).fill(0);
  let offset = 0;
  for (let epoch=0;epoch<epochs;epoch++) {
    const grad = Array(d).fill(0);
    let bias = 0;
    for (const {x,y} of rows) {
      const error = sigmoid(offset+dot(weights,x))-y;
      bias+=error;
      for (let j=0;j<d;j++) grad[j]+=error*x[j];
    }
    offset-=0.12*bias/rows.length;
    for (let j=0;j<d;j++) weights[j]-=0.12*(grad[j]/rows.length+ridge*weights[j]);
  }
  for (let j=0;j<d;j++) {
    weights[j]/=scale[j];
    offset-=weights[j]*mean[j];
  }
  return {arm,ridge,epochs,weights,offset};
}
function metrics(scores,labels) {
  assert.ok(scores.length && scores.every(v => Number.isFinite(v) && v>=0 && v<=1));
  const {pick,loss,brier,ordered,inverted,scoreTies} = grade(scores,labels);
  return {pick,win:labels[pick],loss,brier,correct:ordered-inverted-scoreTies,ties:scoreTies,pairs:ordered};
}
function fit(job,trainWorlds,tuneWorlds,config) {
  const trials = config.ridges.map(ridge => {
    const model = train(job.arm,trainWorlds.flat(),ridge,config.epochs);
    const stats = tuneWorlds.map(w => metrics(w.map(r => predict(model,r)),w.map(r => r.y)));
    const loss = stats.reduce((s,r) => s+r.loss,0)/stats.length;
    const brier = stats.reduce((s,r) => s+r.brier,0)/stats.length;
    return {model,loss,brier};
  }).sort((a,b) => a.loss-b.loss || a.brier-b.brier);
  return {...job,...trials[0],grid:trials.map(({model,loss,brier}) => ({ridge:model.ridge,loss,brier}))};
}
function select(fits) {
  return [...fits].sort((a,b) => a.loss-b.loss || a.brier-b.brier ||
    a.model.weights.length-b.model.weights.length || a.index-b.index)[0].arm;
}
function evaluate(world,models) {
  const scores = Object.fromEntries(Object.keys(world[0].scores).map(key => [key,world.map(r => r.scores[key])]));
  for (const m of models) scores[m.arm] = world.map(r => predict(m,r));
  return scores;
}
module.exports = {predict,metrics,fit,select,evaluate};
