const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const {createHash} = require("node:crypto");
const {execFileSync} = require("node:child_process");
const {freshSeeds} = require("../../audit/l6-pruning-pairs.cjs");
const {policies} = require("./position.cjs");
const root = path.resolve(__dirname,"../..");
const hash = data => createHash("sha256").update(data).digest("hex");
const splits = ["discovery","development","holdout"];

function options(args) {
  const {parseArgs} = require("node:util");
  const {values} = parseArgs({args,options:{smoke:{type:"boolean"},help:{type:"boolean"},
    out:{type:"string"},workers:{type:"string"},hours:{type:"string"},"max-jobs":{type:"string"}}});
  const cores = os.availableParallelism();
  const memorySlots = Math.max(1,Math.floor((os.freemem()/2**30-2)/0.5));
  const limit = Math.min(cores,memorySlots);
  const workers = values.workers === undefined ? Math.min(24,Math.max(1,cores-2),limit) : Number(values.workers);
  if (!Number.isInteger(workers) || workers<1 || workers>limit) throw Error("当前可用工作线程范围 1–"+limit);
  const hours = values.hours === undefined ? Infinity : Number(values.hours);
  const maxJobs = values["max-jobs"] === undefined ? Infinity : Number(values["max-jobs"]);
  if (!(hours>0) || (hours!==Infinity && !Number.isFinite(hours)) ||
      !(maxJobs>0 && (Number.isSafeInteger(maxJobs) || maxJobs===Infinity))) throw Error("无效的时间或任务预算");
  const smoke = !!values.smoke;
  return {help:values.help,workers,smoke,hours,maxJobs,
    out:path.resolve(values.out || path.join(root,"offline-results",smoke ? "l4-oracle-smoke" : "l4-oracle-v1"))};
}

function manifest(smoke) {
  const sizes = smoke ? [1,1,1] : [8,16,64];
  const transfer = require("../l6-public-transfer/fit.json");
  const exclude = ["../p5-own/seeds.json","../p5-own-paired/seeds.json","../p5-capacity/seeds.json",
    "../../audit/p5-own-fresh-seeds.json","../../audit/p5-adjacent-seeds.json"]
    .flatMap(file => Object.values(require(file)).flat());
  exclude.push(...Object.values(transfer.splits).flat(),...require("../../audit/l6-teacher-outcomes.json").groups.map(g => g.seed));
  const seeds = freshSeeds(smoke ? 0x918af : 0x918ac,512,exclude)
    .filter(s => s>=0x10000000 && s<0x80000000);
  const sets = Object.fromEntries(splits.map((split,i) => [split,seeds.splice(0,sizes[i])]));
  const config = {version:1,profile:smoke ? "smoke" : "formal",sets,players:smoke ? [2] : [2,3,4],
    worlds:smoke ? 1 : 48,checkWorlds:smoke ? 1 : 48,allSeats:!smoke,rules:policies,
    keepDiscovery:2,keepDevelopment:1,worldSeedFormula:"0xc0000000 + 128*jobIndex + offset; evaluation starts at offset 64",
    source:"Seeded official engine, one frozen L4 vs released L3; one multi-action public position per game"};
  const paths = new Set([...Object.keys(require.cache).filter(p => p.startsWith(root+path.sep)),
    ...fs.readdirSync(root).filter(name => /^game\..+\.js$/.test(name)).map(name => path.join(root,name)),
    ...["cards.json","trainers.json"].map(name => path.join(root,name))]);
  // Only runtime modules and checked-in inputs are versioned, never output files or the invoking test harness.
  const sources = {};
  for (const file of [...paths].sort()) {
    if (file.endsWith(".test.cjs")) continue;
    sources[path.relative(root,file).split(path.sep).join("/")] = hash(fs.readFileSync(file));
  }
  let commit = null;
  try {commit = execFileSync("git",["rev-parse","HEAD"],{cwd:root,encoding:"utf8",stdio:["ignore","pipe","ignore"]}).trim();} catch {}
  const models = {l3:"training/p4-paired/l3.json",l4Base:"training/p5-own/l4.json",
    l4Paired:"training/p5-own-paired/l4.json",l4FourPlayerNetwork:"training/p5-capacity/models.json"};
  const identity = {config,sources,node:process.version,
    models:Object.fromEntries(Object.entries(models).map(([role,file]) => [role,{file,sha256:sources[file]}]))};
  return {...identity,signature:hash(JSON.stringify(identity)),commit,platform:process.platform,
    hardware:{cpu:os.cpus()[0].model,logical:os.availableParallelism(),ramGiB:os.totalmem()/2**30}};
}

function jobsFor(config,split,rules) {
  const perSeed = config.players.reduce((sum,n) => sum+(config.allSeats ? n : 1),0);
  let index = splits.slice(0,splits.indexOf(split)).reduce((sum,s) => sum+config.sets[s].length*perSeed,0);
  const jobs = [];
  config.sets[split].forEach((seed,k) => {
    for (const n of config.players) for (let seat=0;seat<(config.allSeats ? n : 1);seat++) {
      jobs.push({index:index++,seed,split,n,seat,stage:config.allSeats ? (k+seat)%3 : 2,
        worlds:config.worlds,checkWorlds:config.checkWorlds,rules:rules[n]});
    }
  });
  return jobs;
}
module.exports = {root,hash,splits,options,manifest,jobsFor};
