const {rankedActions, startBranch, advanceBranch, validateModel} = require("./l6-search.cjs");

// Costs count actual engine transitions including the root action. Thresholds are pilot settings.
const limits = Object.freeze({nodes:40, probe:4, width:6, depth:20, margin:0.05});

// Reconsider only the third line. Compare all three at the same horizon before shortening the list again.
function reviewThird(ranked, seat, weights, remaining) {
  const [first, second, third] = ranked;
  if (!third || third.branch.victoryResolved || second.value - third.value > limits.margin ||
      (first.branch.victoryResolved && first.value === 1)) return null;
  const extra = Math.min(limits.probe, Math.floor(remaining / 3));
  if (!extra) return null;
  const before = third.depth;
  let replied = false;
  while (third.depth < before + extra && !third.branch.victoryResolved && !replied) {
    advanceBranch(third, third.depth + 1, seat, weights);
    const event = third.branch.history.at(-1);
    replied = event.seat !== seat && !["end","return"].includes(event.type);
  }
  let cost = third.depth - before;
  for (const line of [first,second]) {
    const prior = line.depth;
    advanceBranch(line, third.depth, seat, weights);
    cost += line.depth - prior;
  }
  const completed = replied || third.branch.victoryResolved;
  const finalists = completed ? [first,second,third].sort((a,b) => b.value-a.value).slice(0,2) : [first,second];
  return {cost, finalists, completed, promoted:finalists.includes(third)};
}

function createAdaptiveTeacher(model, trace, {recheckThird = false} = {}) {
  validateModel(model);
  return game => {
    const ids = rankedActions(game);
    if (ids.length < 2) return ids[0] ?? null;
    const seat = game.currentPlayerIndex, lines = [];
    let nodes = 0;
    function probe() {
      const line = startBranch(game, ids[lines.length]);
      advanceBranch(line, limits.probe, seat, model.weights);
      nodes += line.depth;
      lines.push(line);
    }
    const byValue = (a,b) => b.value - a.value;
    probe();
    probe();
    while (lines.length < ids.length && nodes + limits.probe <= limits.nodes) {
      const [best, second] = [...lines].sort(byValue);
      if (best.branch.victoryResolved && best.value === 1) break;
      const allLost = lines.every(line => line.branch.victoryResolved && line.value === 0);
      // When all tested moves lose under the rollout policy, spend the balance on alternatives.
      if (!allLost && (game.endTriggered || lines.length >= limits.width ||
          best.value - second.value > limits.margin)) break;
      probe();
    }
    const ranked = [...lines].sort(byValue);
    const review = recheckThird && reviewThird(ranked, seat, model.weights, limits.nodes - nodes);
    const finalists = review ? review.finalists : ranked.slice(0,2);
    if (review) nodes += review.cost;
    // Alternate equal-depth extensions so a rival has an opportunity to respond on both lines.
    // Reuse each snapshot and spend unused terminal steps on the surviving line.
    while (nodes < limits.nodes && !finalists.some(line => line.branch.victoryResolved && line.value === 1)) {
      const next = finalists.filter(line => !line.branch.victoryResolved && line.depth < limits.depth)
        .sort((a,b) => a.depth - b.depth)[0];
      if (!next) break;
      const peer = finalists.find(line => line !== next && !line.branch.victoryResolved);
      const allowance = Math.min(limits.nodes - nodes, limits.depth - next.depth);
      const peerLimit = peer && peer.depth > next.depth ? peer.depth - next.depth : Math.ceil(allowance/2);
      const steps = peer ? Math.min(allowance, peerLimit, limits.probe) : allowance;
      const before = next.depth;
      advanceBranch(next, before + steps, seat, model.weights);
      nodes += next.depth - before;
    }
    // Restore root order for exact final ties.
    const chosen = lines.filter(line => finalists.includes(line)).sort(byValue)[0];
    trace?.({nodes, width:lines.length, depth:Math.max(...lines.map(line => line.depth)),
      chosenRank:lines.indexOf(chosen)+1, ...(recheckThird && {reviewed:Boolean(review),
        completed:Boolean(review?.completed), promoted:Boolean(review?.promoted)})});
    return chosen.id;
  };
}
module.exports = {createAdaptiveTeacher, limits};
