function randomSource(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = Math.imul(state ^ (state >>> 15), state | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function createRandomLegalScorer(seed) {
  const random = randomSource(seed);
  return ({ actions }) => {
    const pick = Math.floor(random() * actions.length);
    return actions.map((action,i) => ({ id: action.id, value: Number(i === pick) }));
  };
}

module.exports = {randomSource, createRandomLegalScorer};
