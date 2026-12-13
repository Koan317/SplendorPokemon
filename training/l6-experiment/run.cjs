// Library only. A future approved batch supplies options, models and budgets.
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const {atomic,lock} = require("../l4-oracle/run.cjs");
const {runJobs} = require("../l4-oracle/workers.cjs");
const {plan} = require("./plan.cjs");
const {validate} = require("./game.cjs");
const {identity,pack,verify,fingerprint} = require("./archive.cjs");

async function run(options,models,{out,workers=1,maxJobs=Infinity,signal=new AbortController().signal,controls,progress}) {
  assert.ok(Number.isSafeInteger(workers) && workers>0);
  assert.ok(maxJobs===Infinity || (Number.isSafeInteger(maxJobs) && maxJobs>0));
  const stage = plan(options,models);
  const current = identity(stage);
  fs.mkdirSync(out,{recursive:true});
  const guard = await lock(fs.realpathSync(out));
  try {
    const file = path.join(out,"identity.json"), cache = path.join(out,"checkpoints");
    if (!fs.existsSync(file)) {
      assert.equal(fs.readdirSync(out).length,0,"Use an empty output directory");
      atomic(file,JSON.stringify(current));
    }
    const manifest = JSON.parse(fs.readFileSync(file));
    const {signature,spec} = manifest;
    assert.equal(fingerprint(spec),signature);
    const changes = Object.keys(current.spec).filter(k=>fingerprint(spec[k])!==fingerprint(current.spec[k]));
    assert.equal(signature,current.signature,"Resume mismatch: "+changes.join(", "));
    fs.mkdirSync(cache,{recursive:true});
    const log = event=>fs.appendFileSync(path.join(out,"RUN.jsonl"),
      JSON.stringify({...event,signature,time:new Date().toISOString()})+"\n");
    const rows = [], pending = [];
    const checkpoint = j=>path.join(cache,j.index+".json");
    for (const job of stage.jobs) {
      if (!fs.existsSync(checkpoint(job))) { pending.push(job); continue; }
      const saved = JSON.parse(fs.readFileSync(checkpoint(job)));
      assert.equal(saved.signature,signature);
      assert.equal(fingerprint(saved.row),saved.sha256);
      validate(saved.row,job,stage);
      rows.push(saved.row);
    }
    const tasks = pending.slice(0,maxJobs).map(job=>({job,models:stage.models,config:{search:stage.config.search,
      maxActions:stage.config.maxActions}}));
    // Keep an earlier partial return distinct if a resumed worker or tar fails.
    const tar = path.join(out,"RETURN.tar.gz");
    if (fs.existsSync(tar)) fs.renameSync(tar,tar+".previous");
    log({event:"start",workers,restored:rows.length,scheduled:tasks.length,commit:current.commit,
      commitError:current.commitError,environment:current.environment});
    try {
      await runJobs(tasks,workers,signal,{log,progress:()=>{},save(row,{job}) {
        if (job.kind==="attribution") {
          const {base,both} = controls[job.index];
          Object.assign(row.results,{base,both});
        }
        validate(row,job,stage);
        atomic(checkpoint(job),JSON.stringify({signature,sha256:fingerprint(row),row}));
        rows.push(row);
        progress?.(rows.length);
      }},require.resolve("./game.cjs"));
      rows.sort((a,b)=>a.index-b.index);
      return pack(out,manifest,stage,rows,log);
    } catch (error) {
      log({event:"failed",error:error.message});
      throw error;
    }
  } finally { guard.close(); }
}
module.exports = {run,verify};
