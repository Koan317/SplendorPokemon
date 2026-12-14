// Browser and simulator inject their own asset loader. Only published levels have a model path.
const PUBLISHED_MODEL_PATHS = Object.freeze({
  1: "training/p4-baseline/l2.json",
  2: "training/p4-paired/l3.json",
  3: Object.freeze({
    base: "training/p5-own/l4.json",
    pair: "training/p5-own-paired/l4.json",
    capacity: "training/p5-capacity/models.json",
    threat: "training/p5-threat/l4.json",
    cards: "cards.json"
  })
});

// Frozen calibration v2. Each number is the percentage of the original L2 score.
const L3_L2_PERCENT = Object.freeze({2:80, 3:75, 4:60});

async function loadPublishedPolicy(level, paths, loadModel, getPolicy) {
  if (level === 2) {
    const [model, scoreL2] = await Promise.all([loadModel(paths), getPolicy(1)]);
    const scoreL3 = createPairedScorer(model, level);
    const bySize = new Map(Object.entries(L3_L2_PERCENT).map(([size, percent]) =>
      [Number(size), createAdjustedL3(scoreL3, scoreL2, percent)]));
    return input => {
      const score = bySize.get(input.observation.playerCount);
      if (!score) throw new RangeError("Invalid L3 table size");
      return score(input);
    };
  }
  if (level !== 3) return createPairedScorer(await loadModel(paths), level);
  const entries = await Promise.all(Object.entries(paths).map(async ([name,file]) => [name,await loadModel(file)]));
  const {cards,...assets} = Object.fromEntries(entries);
  // Use the same frozen scorer as offline acceptance, with public observations only.
  return createL4Candidate({
    createOwnPairScorer, createCapacityScorer, capacityFeatures: CAPACITY_FEATURES,
    threatFeatureNames: THREAT_FEATURES, threatFeatures, valueProbability, scoreInterference,
    publicCounterfactualBoard, simulateGameAction, enumerateActions, prepareDecision, applyGameAction
  },assets,cards);
}

function createGameScorer(modelPaths, loadModel) {
  const pending = new Map();
  function getPolicy(level) {
    if (!modelPaths[level]) throw new RangeError("Missing published policy");
    if (!pending.has(level)) {
      const policy = loadPublishedPolicy(level,modelPaths[level],loadModel,getPolicy)
        .catch(error => {
          pending.delete(level);
          throw error;
        });
      pending.set(level, policy);
    }
    return pending.get(level);
  }
  return async input => (await getPolicy(input.difficulty))(input);
}
