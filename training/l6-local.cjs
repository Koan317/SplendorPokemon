// Run with Node on a multicore CPU. All policies, data and evaluation stay local.
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const assert = require("node:assert/strict");
const {createHash} = require("node:crypto");
const {isMainThread, parentPort, workerData} = require("node:worker_threads");
const sim = require("../game.simulation.cjs");
const {play, baseline, sample} = require("./l6-pilot.cjs");
const {budget, createTeacher, rankedActions} = require("./l6-search.cjs");
const {runSeedShards} = require("./seed-workers.cjs");
const {randomSource} = require("./random-legal.cjs");
const {fit, metrics} = require("./p4-fit.cjs");
const {interval} = require("../audit/seed-interval.cjs");
const pilot = require("./l6-pilot/model.json");
const previous = require("./l6-pilot/report.json");
const pilotPolicy = createTeacher(pilot);

function makeSeeds() {
  const random = randomSource(1260901);
  const used = new Set(Object.values(previous.splits).flat());
  function draw(count) {
    const seeds = [];
    while (seeds.length < count) {
      const seed = Math.floor(random() * 2**32);
      if (used.has(seed)) continue;
      seeds.push(seed);
      used.add(seed);
    }
    return seeds;
  }
  return {train: draw(96), validation: draw(24), matches: draw(24)};
}

function diagnose({seed, seat, winner}) {
  let root;
  const replay = play(4, seed, game => game.currentPlayerIndex === seat ? pilotPolicy(game) : baseline(game), game => {
    if (!root && game.currentPlayerIndex === seat && game.turn >= 8 && sim.enumerateActions(game).length >= 3) {
      root = structuredClone(game);
    }
  });
  assert.equal(replay.winner, winner);
  if (!root) return {seed, seat, choices: []};
  const choices = rankedActions(root).map(id => {
    const game = sim.simulateGameAction(root, id);
    while (!game.victoryResolved && game.history.length < 600) sim.applyGameAction(game, baseline(game));
    assert.ok(game.victoryResolved);
    return {id, winner: sim.rankPlayers(game)[0].index};
  });
  return {seed, seat, turn: root.turn, step: root.history.length, choices};
}

function evaluateSeed({seed, model}) {
  const policies = {pilot: pilotPolicy, refit: createTeacher(model), wider: createTeacher(model, 4)};
  const games = [];
  for (const n of [2,3,4]) {
    const reference = play(n, seed, baseline);
    for (let seat = 0; seat < n; seat++) {
      const row = {n, seat, baseline: reference};
      for (const [name, policy] of Object.entries(policies)) {
        row[name] = play(n, seed, game => game.currentPlayerIndex === seat ? policy(game) : baseline(game));
      }
      games.push(row);
    }
  }
  return {seed, games};
}

function runJob(job) {
  if (job.type === "sample") return sample([job.seed]);
  if (job.type === "diagnose") return diagnose(job);
  if (job.type === "matches") return evaluateSeed(job);
  throw new Error("Unknown L6 job");
}

async function timedJobs(jobs, workers) {
  const start = performance.now();
  const results = await runSeedShards(__filename, jobs, workers);
  return {results, seconds: (performance.now() - start) / 1000};
}

function summarize(groups) {
  const comparisons = [["pilot","baseline"], ["refit","pilot"], ["wider","refit"], ["wider","baseline"]];
  return [2,3,4].map(n => {
    const wins = row => Object.fromEntries(["baseline","pilot","refit","wider"]
      .map(name => [name, Number(row[name].winner === row.seat)]));
    const bySeed = groups.map(group => group.games.filter(g => g.n === n).map(wins));
    const totals = bySeed.flat();
    const counts = Object.fromEntries(Object.keys(totals[0]).map(name =>
      [name, totals.reduce((sum,row) => sum + row[name], 0)]));
    const differences = comparisons.map(([a,b]) => {
      const paired = bySeed.map(rows => rows.reduce((sum,row) => sum + row[a] - row[b], 0) / n);
      return {a, b, delta: (counts[a]-counts[b])/totals.length, ci95: interval(paired)};
    });
    return {n, gamesPerPolicy: totals.length, counts, differences};
  });
}

async function main() {
  const args = process.argv.slice(2);
  if (!(args.length === 0 || (args.length === 2 && args[0] === "--workers" && /^[1-9]\d*$/.test(args[1])))) {
    throw new Error("Usage: node training/l6-local.cjs [--workers N]");
  }
  const limit = Math.min(24, os.availableParallelism());
  const requested = Number(args[1]);
  if (args.length && requested > os.availableParallelism()) throw new RangeError("Worker count exceeds available CPUs");
  const sizes = args.length ? [requested] : [...new Set([Math.min(8,limit),limit])];
  const seeds = makeSeeds();
  const jobs = list => list.map(seed => ({type:"sample", seed}));
  const warmup = seeds.train.slice(0,24);
  let fastest = Infinity, workers, first;
  for (const size of sizes) {
    const {results, seconds} = await timedJobs(jobs(warmup), size);
    console.log("Training benchmark: %d games, %d workers, %s s", warmup.length*3, size, seconds.toFixed(2));
    if (seconds < fastest) { fastest = seconds; workers = size; first = results; }
  }
  console.log("Using %d workers", workers);
  const remaining = await runSeedShards(__filename, jobs([...seeds.train.slice(24), ...seeds.validation]), workers);
  const train = [...first, ...remaining.slice(0, seeds.train.length-24)].flat();
  const validation = remaining.slice(seeds.train.length-24).flat();
  const {model, report} = fit(train, validation, 5, sim.threatFeatureNames);
  console.log("Fitted %d rows; selected epoch %d; evaluating frozen policies", train.length, report.bestEpoch);
  const losses = previous.matches.filter(row => row.n === 4 && row.winner !== row.seat);
  const replay = await runSeedShards(__filename, losses.map(row => ({...row,type:"diagnose"})), workers);
  const groups = await runSeedShards(__filename, seeds.matches.map(seed => ({type:"matches",seed,model})), workers);
  const summary = summarize(groups);
  const sha256 = value => createHash("sha256").update(JSON.stringify(value)).digest("hex");
  const results = {seeds, depth:budget.depth, widths:{pilot:2, refit:2, wider:4}, pilotHash:sha256(pilot),
    modelHash:sha256(model), training:report, validationPilot:metrics(pilot.weights,validation),
    validationChance:metrics(null,validation), replay, summary, groups};
  const dir = path.join(__dirname, "l6-local");
  fs.mkdirSync(dir,{recursive:true});
  for (const [name, value] of [["model",model],["report",results]]) {
    // Keep an interrupted write from truncating an existing output.
    const file = path.join(dir,name+".json"), temp = file+"."+process.pid+".tmp";
    fs.writeFileSync(temp, JSON.stringify(value)+"\n");
    fs.renameSync(temp,file);
  }
  console.table(summary.map(s => ({players:s.n, games:s.gamesPerPolicy, ...s.counts})));
}

if (require.main === module) {
  if (isMainThread) main().catch(error => {console.error(error); process.exitCode = 1;});
  else parentPort.postMessage(workerData.map(runJob));
}
