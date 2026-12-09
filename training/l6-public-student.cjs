// Offline experiment. Neither the student nor the world sampler takes an authoritative game.
const sim = require("../game.simulation.cjs");
const {base, paired} = require("./p5-capacity-data.cjs");
const {makeScorer} = require("../audit/p5-capacity-matches.cjs");
const {randomSource} = require("./random-legal.cjs");
const {evaluateBranch, validateModel} = require("./l6-search.cjs");
const teacher = require("./l6-local/model.json");
const library = require("../cards.json");
validateModel(teacher);

const fourPlayerReference = makeScorer("networkAll");
const pairedReference = makeScorer("incumbent");
function reference(input) {
  return input.observation.playerCount === 4 ? fourPlayerReference(input) : pairedReference(input);
}

function sampleWorld(input, seed) {
  const board = sim.publicCounterfactualBoard(input);
  const observation = input.observation;
  const seen = new Set();
  function visit(card) {
    if (!card) return;
    seen.add(card.id);
    for (const base of card.underCards || card.stackedCards || card.consumedCards || []) visit(base);
  }
  Object.values(observation.market).flat().forEach(visit);
  for (const p of observation.players) [...p.hand,...p.reserved].forEach(visit);
  const decks = sim.buildDecksFromLibrary(library, randomSource(seed));
  for (const tier of Object.keys(decks)) decks[tier] = decks[tier].filter(card => !seen.has(card.id));
  return {...board, decks, history:observation.history, historyComplete:observation.historyComplete};
}

function shortlist(input) {
  const n = input.observation.playerCount;
  const {scores,options} = sim.capacityChoices(input,base,paired,n === 4 ? Infinity : 3);
  const baseline = n === 4 ? fourPlayerReference(input) : scores;
  const ranked = Array.from(baseline, (row,index) => ({...row,index})).sort((a,b) => b.value-a.value);
  const byIndex = new Map(options.map(o => [o.index,o]));
  // Keep the exact winner, loss and forced-action decisions of the reference.
  const choices = ranked.slice(0,3).filter(r => byIndex.has(r.index)).map(r => ({
    ...r, x:[...byIndex.get(r.index).x,r.value]
  }));
  return {scores:baseline, choices:choices[0]?.id === ranked[0]?.id ? choices : []};
}

function labelPosition(input, choices, seeds) {
  return seeds.map(seed => {
    const world = sampleWorld(input,seed);
    return choices.map(c => evaluateBranch(world,c.id,teacher.weights).value);
  });
}

function adjustedValues(choices,weights) {
  const anchor = choices[0];
  const anchorUtility = sim.capacityUtility(weights,anchor.x);
  return choices.map((c,i) => {
    if (i === 0) return anchor.value;
    const teacherGap = sim.capacityUtility(weights,c.x)-anchorUtility;
    return Math.max(1e-9,Math.min(1-1e-9,(c.value+anchor.value+teacherGap)/2));
  });
}

function trainingPhase(input) {
  return input.actions.length >= 3 && !input.observation.perTurn.primaryAction;
}

function student(model,trace,restrictPhase = true) {
  return input => {
    if (input.actions.length <= 1 || (restrictPhase && !trainingPhase(input))) return reference(input);
    const {scores,choices} = shortlist(input);
    if (choices.length < 2) return scores;
    const values = adjustedValues(choices,model[input.observation.playerCount]);
    choices.forEach((c,i) => {scores[c.index].value = values[i];});
    trace?.(scores.reduce((a,b) => b.value>a.value ? b : a).id !== choices[0].id);
    return scores;
  };
}
module.exports = {reference,sampleWorld,shortlist,labelPosition,adjustedValues,trainingPhase,student};
