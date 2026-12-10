const assert=require("node:assert/strict");
const {estimate}=require("../l6-diagnostic/statistics.cjs");
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const top=a=>a.indexOf(Math.max(...a));
const categories=["corrected","persistent","introduced"];

function grade(scores,labels) {
  const pick=top(scores), best=top(labels);
  let ordered=0,inverted=0,scoreTies=0,labelTies=0;
  for(let i=0;i<labels.length;i++) for(let j=0;j<i;j++) {
    const sign=Math.sign((scores[i]-scores[j])*(labels[i]-labels[j]));
    if(labels[i]===labels[j]) labelTies++;
    else {
      ordered++;
      inverted+=Number(sign<0);
      scoreTies+=Number(sign===0);
    }
  }
  // labels may be empirical probabilities. Expected Brier against individual binary outcomes.
  const brier=mean(scores.map((v,i)=>v*v-2*v*labels[i]+labels[i]));
  return {pick,best,loss:labels[best]-labels[pick],accuracyGain:labels[pick],
    brier,bias:mean(scores.map((v,i)=>v-labels[i])),ordered,inverted,scoreTies,labelTies};
}

function compare(s10,s20,y,ids) {
  const ten=grade(s10,y),twenty=grade(s20,y);
  const category=Math.min(...y)===Math.max(...y)?"indistinguishable":
    ten.loss>0 ? (twenty.loss>0?"persistent":"corrected") : (twenty.loss>0?"introduced":"bothCorrect");
  return {ten,twenty,category,type10:ids[ten.pick].split(":")[0],type20:ids[twenty.pick].split(":")[0],
    bestId:ids[ten.best],id10:ids[ten.pick],id20:ids[twenty.pick],gain:ten.loss-twenty.loss};
}

function ledger(task) {
  const {record:r,oracle:o,job}=task;
  const slate=r.scopes.l6,ids=slate.map(i=>r.ids[i]),k=r.selection.length;
  assert.deepEqual(o.ids,r.ids);
  assert.deepEqual([o.phase,o.step,o.job.n,o.job.seat,o.job.seed],[r.phase,r.step,r.n,r.seat,r.seed]);
  assert.equal(o.search.length,k*2);
  assert.deepEqual(o.search.slice(0,k),r.selection);
  const labels=w=>slate.map(i=>Number(w[i][0]===r.seat));
  const validation=o.search.slice(k).map(labels);
  const publicLabels=slate.map((_,j)=>mean(validation.map(w=>w[j])));
  const sourceLabels=slate.map(i=>Number(r.original[r.actualIndices.indexOf(i)][0]===r.seat));
  const observations={};
  for(const policy of ["l3","l4"]) {
    const measure=(s,y)=>compare(s.map(v=>v[policy+"d10"]),s.map(v=>v[policy+"d20"]),y,ids);
    observations[policy]={
      source:measure(r.trueScores,sourceLabels),
      sampled:r.scores.map((s,w)=>measure(s,labels(r.selection[w]))),
      public:compare(...[10,20].map(d=>slate.map((_,i)=>mean(r.scores.map(w=>w[i][policy+"d"+d])))),publicLabels,ids)
    };
  }
  return {...job,phase:r.phase,step:r.step,observations,slate:ids,sourceLabels,sourceScores:r.trueScores};
}

function stats(records) {
  const counts={},metrics={};
  for(const r of records) counts[r.category]=(counts[r.category]||0)+1;
  for(const d of ["ten","twenty"]) {
    const sum=k=>records.reduce((s,r)=>s+r[d][k],0);
    const ordered=sum("ordered"), inverted=sum("inverted"),scoreTies=sum("scoreTies");
    metrics[d]={brier:mean(records.map(r=>r[d].brier)),bias:mean(records.map(r=>r[d].bias)),
      meanRegret:mean(records.map(r=>r[d].loss)),ordered,inverted,scoreTies,labelTies:sum("labelTies"),
      strictErrorRate:ordered?inverted/ordered:null,tieAdjustedError:ordered?(inverted+scoreTies/2)/ordered:null};
  }
  return {observations:records.length,counts,metrics,gain:estimate(records,r=>r.gain),
    grossRecovered:records.reduce((s,r)=>s+Math.max(0,r.gain),0),
    grossLost:records.reduce((s,r)=>s+Math.max(0,-r.gain),0)};
}

function summarizeLedger(rows) {
  const groups=new Map();
  for(const row of rows) for(const [policy,views] of Object.entries(row.observations)) {
    for(const [view,data] of Object.entries(views)) for(const item of [].concat(data)) {
      const prefix=[policy,view,row.n].join("/");
      for(const suffix of ["all","phase/"+row.phase,"action/"+item.type10,"phase/"+row.phase+"/action/"+item.type10]) {
        const key=prefix+"/"+suffix;
        if(!groups.has(key)) groups.set(key,[]);
        groups.get(key).push({...item,seed:row.seed});
      }
    }
  }
  return Object.fromEntries([...groups].map(([key,records])=>[key,stats(records)]));
}
module.exports={ledger,grade,compare,summarizeLedger,categories,mean,top};
