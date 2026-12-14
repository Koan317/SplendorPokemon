// Both experiments see identical public action rows and the same frozen incumbent.
const CAPACITY_FEATURES = [...OWN_PAIR_FEATURES,"incumbentProbability"];

function capacityChoices(input,base,paired,limit) {
  const {scores,options} = ownFinalists(input,base,limit);
  adjustOwnPairScores(scores,options.filter(o => o.rank<=3),paired,input.observation.playerCount);
  const best = scores.reduce((a,b) => b.value>a.value ? b : a);
  const anchor = options.find(o => o.id===best.id);
  for (const o of options) o.x.push(scores[o.index].value);
  return {scores,options,anchor};
}

function capacityUtility(model,raw) {
  const x = raw.map((v,i) => Math.max(-6,Math.min(6,(v-model.mean[i])/model.scale[i])));
  if (model.kind==="linear") return model.weights.reduce((s,w,i) => s+w*x[i],0);
  return model.hidden.reduce((sum,w,h) => {
    const z = w.reduce((s,v,i) => s+v*x[i],model.bias[h]);
    return sum+model.output[h]*Math.tanh(z);
  },0);
}

function createCapacityScorer(models,base,paired,limit,trace) {
  if (![3,Infinity].includes(limit)) throw new RangeError("Invalid candidate scope");
  const dim=CAPACITY_FEATURES.length;
  const vector=(v,n) => Array.isArray(v) && v.length===n && v.every(Number.isFinite);
  for (const n of [2,3,4]) {
    const m=models?.[n];
    if (!m || !vector(m.mean,dim) || !vector(m.scale,dim) || !m.scale.every(s => s>0) ||
        !(m.kind==="linear" && vector(m.weights,dim) || m.kind==="network" &&
        Array.isArray(m.hidden) && m.hidden.length===8 && m.hidden.every(w => vector(w,dim)) &&
        vector(m.bias,8) && vector(m.output,8))) throw new RangeError("Invalid action utility model");
  }
  return input => {
    const {scores,options,anchor} = capacityChoices(input,base,paired,limit);
    if (!anchor || options.length<2) return scores;
    const model = models[input.observation.playerCount];
    const anchorValue = scores[anchor.index].value;
    const anchorUtility = capacityUtility(model,anchor.x);
    for (const o of options) {
      if (o===anchor) continue;
      const gain = capacityUtility(model,o.x)-anchorUtility;
      const value = 0.5*(scores[o.index].value+anchorValue+gain);
      scores[o.index].value = Math.max(1e-9,Math.min(1-1e-9,value));
    }
    if (trace) {
      const selected=scores.reduce((a,b) => b.value>a.value ? b : a);
      trace({changed:selected.id!==anchor.id,rank:options.find(o => o.id===selected.id)?.rank,
        referenceId:anchor.id,selectedId:selected.id});
    }
    return scores;
  };
}
