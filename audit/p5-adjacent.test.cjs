const test = require("node:test");
const assert = require("node:assert/strict");
const {summarize} = require("./p5-adjacent-development.cjs");
const {interval} = require("./seed-interval.cjs");

test("Equal adjacent performances on each deck yield a zero paired gap despite varying deck outcomes", () => {
  const groups = [0,1].map(seed => {
    const games = [];
    for (const players of [2,3,4]) {
      for (const high of [2,3,4]) {
        for (let seat=0;seat<players;seat++) {
          const win = high === 4 || seed === 0;
          games.push({high,players,seat,winner:win ? seat : (seat+1)%players});
        }
      }
    }
    return {seed,games};
  });
  for (const group of summarize(groups)) {
    assert.deepEqual(group.pairs.map(row => row.rate),[0.5,0.5,1]);
    assert.deepEqual(group.gaps.map(row => row.mean),[0,0.5]);
    assert.deepEqual(group.gaps[0].ci95,[0,0]);
    assert.deepEqual(group.gaps[1].ci95,[0,1]);
  }
  groups[0].games.pop();
  assert.throws(() => summarize(groups));
});

test("Shared seed interval reproduces all archived P4 paired acceptance intervals", () => {
  const report = require("./p4-paired-acceptance.json");
  for (const [i,group] of report.groups.entries()) {
    const bySeed = new Map();
    for (const game of group.games) {
      const rate = bySeed.get(game.seed) ?? 0;
      bySeed.set(game.seed,rate+Number(game.winner === game.seat)/group.players);
    }
    assert.deepEqual(interval([...bySeed.values()]),report.summary.results[i].ci95);
  }
});
