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

async function loadPublishedPolicy(level, paths, loadModel) {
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
  return async input => {
    const level = input.difficulty;
    if (!modelPaths[level]) throw new RangeError("Missing published policy");
    if (!pending.has(level)) {
      const policy = loadPublishedPolicy(level,modelPaths[level],loadModel)
        .catch(error => {
          pending.delete(level);
          throw error;
        });
      pending.set(level, policy);
    }
    return (await pending.get(level))(input);
  };
}
