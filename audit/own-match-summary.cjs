const assert = require("node:assert/strict");
const {metrics} = require("../training/p4-fit.cjs");
const {interval} = require("./seed-interval.cjs");

function summarizeOwnMatches(groups,archive) {
  return [2,3,4].map(n => {
    const rates = [], deltas = [], samples = [];
    let wins = 0;
    for (const {seed,games} of groups) {
      const selected = games.filter(g => g.n === n);
      assert.deepEqual(selected.map(g => g.seat),Array.from({length:n},(_,i) => i));
      const groupWins = selected.filter(g => g.winner === g.seat).length;
      wins += groupWins;
      rates.push(groupWins/n);
      for (const g of selected) for (const prediction of g.predictions) {
        samples.push({prediction,label:Number(g.winner === g.seat),playerCount:n});
      }
      if (archive) {
        const old = archive.get(seed).filter(g => g.n === n);
        assert.deepEqual(old.map(g => g.seat),selected.map(g => g.seat));
        deltas.push((groupWins-old.filter(g => g.winner===g.seat).length)/n);
      }
    }
    const games = groups.length*n;
    return {players:n,wins,games,winRate:wins/games,ci95:interval(rates),
      ...(archive && {pairedGain:deltas.reduce((a,b) => a+b,0)/groups.length,gainCI95:interval(deltas)}),
      predictions:samples.length,metrics:metrics(null,samples),
      equalChance:metrics(null,samples.map(({label,playerCount}) => ({label,playerCount})))};
  });
}

module.exports = {summarizeOwnMatches};
