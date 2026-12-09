// Browser and simulator inject their own asset loader. Only published levels have a model path.
const PUBLISHED_MODEL_PATHS = Object.freeze({1: "training/p4-baseline/l2.json", 2: "training/p4-paired/l3.json"});

function createGameScorer(modelPaths, loadModel) {
  const pending = new Map();
  return async input => {
    const level = input.difficulty;
    if (!modelPaths[level]) return scoreLegacyActions(input);
    if (!pending.has(level)) {
      const policy = Promise.resolve().then(() => loadModel(modelPaths[level]))
        .then(model => createPairedScorer(model, level))
        .catch(error => {
          pending.delete(level);
          throw error;
        });
      pending.set(level, policy);
    }
    return (await pending.get(level))(input);
  };
}
