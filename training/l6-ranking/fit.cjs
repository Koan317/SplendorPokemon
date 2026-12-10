const assert = require("node:assert/strict");
const {arms} = require("../l6-features/encoder.cjs");
const {predict} = require("../l6-features/models.cjs");

const features = ["base","base+color+action"];
const sigmoid = z => 1/(1+Math.exp(-z));
const dot = (a,b) => a.reduce((s,v,i)=>s+v*b[i],0);
const top = values => values.indexOf(Math.max(...values));

// Each informative root has unit mass, split equally between its informative
// worlds and then between comparisons in that world. Terminal leaves already
// have an exact score and cannot provide a learnable win/loss inversion.
function examples(roots,arm,objective) {
  const result=[];
  let activeRoots=0,activeWorlds=0;
  for (const root of roots) {
    const worlds=[];
    for (const leaves of root.worlds) {
      const live=leaves.filter(l=>l.known===null).map(l=>({x:arms[arm].flatMap(k=>l.x[k]),y:l.y}));
      const pairs=[];
      if (objective==="pair") {
        for (const win of live.filter(l=>l.y===1)) for (const loss of live.filter(l=>l.y===0)) {
          pairs.push({x:win.x.map((v,j)=>v-loss.x[j]),y:1});
        }
      }
      const rows=objective==="pair" ? pairs : live;
      if (rows.length) worlds.push(rows);
    }
    if (worlds.length) activeRoots++;
    activeWorlds+=worlds.length;
    for (const rows of worlds) for (const row of rows) result.push({...row,weight:1/(worlds.length*rows.length)});
  }
  assert.ok(result.length,"No informative training observations");
  for (const row of result) row.weight/=activeRoots;
  return {rows:result,activeRoots,activeWorlds};
}

function fitGrid(job,train,tune,config) {
  const {arm,objective}=job;
  const point=examples(train,arm,"point");
  const dataset=objective==="pair" ? examples(train,arm,"pair") : point;
  const d=point.rows[0].x.length;
  const center=Array(d).fill(0),scale=Array(d).fill(0);
  for (const {x,weight} of point.rows) for (let j=0;j<d;j++) center[j]+=weight*x[j];
  for (const {x,weight} of point.rows) for (let j=0;j<d;j++) scale[j]+=weight*(x[j]-center[j])**2;
  for (let j=0;j<d;j++) scale[j]=Math.sqrt(scale[j]) || 1;
  // Constant features (including the old bias column) have zero variance.
  for (let j=0;j<d;j++) if (scale[j]<1e-10) scale[j]=1;
  const rows=dataset.rows.map(r=>({...r,x:r.x.map((v,j)=>(v-(objective==="pair"?0:center[j]))/scale[j])}));
  const trials=config.ridges.map(ridge=>{
    const w=Array(d).fill(0);
    let b=0;
    for (let epoch=0;epoch<config.epochs;epoch++) {
      const gradient=Array(d).fill(0);
      let bias=0;
      for (const r of rows) {
        const error=r.weight*(sigmoid(b+dot(w,r.x))-r.y);
        bias+=error;
        for (let j=0;j<d;j++) gradient[j]+=error*r.x[j];
      }
      if (objective==="point") b-=0.12*bias;
      for (let j=0;j<d;j++) w[j]-=0.12*(gradient[j]+ridge*w[j]);
    }
    const weights=w.map((v,j)=>v/scale[j]);
    let offset=b-dot(weights,center);
    if (objective==="pair") {
      // Pair differences identify no intercept. Anchor only its location on
      // training leaves for the secondary cross-world score average.
      const logits=point.rows.map(r=>dot(weights,r.x)+offset);
      const target=point.rows.reduce((s,r)=>s+r.weight*r.y,0);
      let lo=-64,hi=64;
      for (let i=0;i<50;i++) {
        const mid=(lo+hi)/2;
        const mean=point.rows.reduce((s,r,j)=>s+r.weight*sigmoid(logits[j]+mid),0);
        if (mean<target) lo=mid; else hi=mid;
      }
      offset+=(lo+hi)/2;
    }
    const model={arm,objective,weights,offset,ridge};
    assert.ok(weights.every(Number.isFinite) && Number.isFinite(offset));
    const wins=tune.reduce((s,r)=>s+r.worlds.reduce((sum,w)=>sum+w[top(w.map(l=>predict(model,l)))].y,0),0);
    return {model,wins};
  });
  // Every tuning root has precisely nine worlds. Keep grid order on ties.
  const best=trials.reduce((a,b)=>a.wins>=b.wins?a:b);
  return {...job,model:best.model,wins:best.wins,grid:trials.map(t=>({ridge:t.model.ridge,wins:t.wins})),
    activeRoots:dataset.activeRoots,activeWorlds:dataset.activeWorlds,examples:rows.length};
}
function gate(fits) {
  const eligible=fits.filter(f=>f.objective==="pair" && f.wins>fits.find(p=>p.arm===f.arm && p.objective==="point").wins);
  eligible.sort((a,b)=>b.wins-a.wins || features.indexOf(a.arm)-features.indexOf(b.arm));
  return eligible[0]?.key ?? null;
}
module.exports={features,examples,fitGrid,gate,top};
