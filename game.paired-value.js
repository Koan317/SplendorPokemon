// Learn the advantage of choosing the public-view action over the self-only action.
const PAIR_FEATURES = ["bias","players","selfPoints","rivalPoints","closing","publicBuy","publicReserve",
  "publicEvolve","selfBuy","selfReserve","pointDifference","discountDifference","opportunityDifference",
  "publicPreference","selfPreference"];

function selfOnlyView(input) {
  return {...input,observation:{...input.observation,players:input.observation.players.filter(p => p.isSelf),history:[]}};
}

function raceLogits(rows, weights) {
  return rows.map(({x}) => weights.reduce((sum,w,i) => sum + w*x[i],0));
}

function firstMaximum(values) {
  let best = 0;
  for (let i=1; i<values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}

function compareRaceActions(input, model) {
  const rows = raceActionRows(input);
  const visible = raceLogits(rows,model.weights);
  const full = firstMaximum(visible);
  if (rows.length < 2 || input.observation.players.length === 1) return {visible,full,blind:full};
  const masked = raceLogits(raceActionRows(selfOnlyView(input)), model.weights);
  const blind = firstMaximum(masked);
  if (full === blind) return {visible,masked,full,blind};
  const a = rows[full].x, b = rows[blind].x;
  const type = input.actions[full].type, other = input.actions[blind].type;
  const x = [1,a[1],input.observation.players.find(p => p.isSelf).trophies/18,a[13],Number(input.observation.endTriggered),
    Number(type === "buy"),Number(type === "reserve"),Number(type === "evolve"),
    Number(other === "buy"),Number(other === "reserve"),a[4]-b[4],a[5]-b[5],
    a[RACE_FEATURES.indexOf("securedNextCapture")]-b[RACE_FEATURES.indexOf("securedNextCapture")],
    visible[full]-visible[blind],masked[blind]-masked[full]];
  return {visible,masked,full,blind,x};
}

function createPairedScorer(model, difficulty) {
  if (model?.version !== 3) return createTrainedScorer(model,difficulty);
  if (difficulty !== 2 || model.difficulty !== 2 || model.base?.version !== 2 ||
    JSON.stringify(model.features) !== JSON.stringify(PAIR_FEATURES) ||
    !Array.isArray(model.weights) || model.weights.length !== PAIR_FEATURES.length || !model.weights.every(Number.isFinite)) {
    throw new RangeError("Incompatible paired value model");
  }
  createTrainedScorer(model.base,difficulty);
  const base = {...model.base,weights:model.base.weights.slice()};
  const weights = model.weights.slice();
  return input => {
    const pair = compareRaceActions(input,base);
    let logits = pair.visible;
    if (pair.x && weights.reduce((sum,w,i) => sum+w*pair.x[i],0) <= 0) {
      // Retain the public position's mean log-odds when using the self-only ranking.
      const shift = logits.reduce((sum,v,i) => sum+v-pair.masked[i],0)/logits.length;
      logits = pair.masked.map(v => v+shift);
    }
    return logits.map((v,i) => ({id:input.actions[i].id,value:1/(1+Math.exp(-v))}));
  };
}
