const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const {evaluate} = require("./p5-matches.cjs");
const {metrics} = require("../training/p4-fit.cjs");
const {threatSamples} = require("../training/p5-threat-fit.cjs");

async function main() {
  const firstSeed = 54000, count = 64;
  const model = require("../training/p5-intervention/l4.json");
  const base = require("../training/p4-paired/l3.json");
  const frozen = require("./p5-paired-development.json");
  const hashes = [base,model].map(m => createHash("sha256").update(JSON.stringify(m)).digest("hex"));
  if (hashes.some((h,i) => h !== frozen.modelHashes[i])) throw Error("Acceptance model differs from development");
  const report = await evaluate(firstSeed,count,model);
  const rows = await threatSamples(firstSeed,count);
  report.threatPrediction = {seatSamples:rows.length,equalChance:metrics(null,rows),model:metrics(model.threat.weights,rows)};
  const s = report.summary;
  report.gates = {complete:s.completed,own:s.ownDelta.ci95[0] >= 0,target:s.targetDelta.mean < 0};
  report.accepted = Object.values(report.gates).every(Boolean);
  fs.writeFileSync(path.join(__dirname,"p5-acceptance.json"),JSON.stringify(report)+"\n");
  console.log(JSON.stringify({gates:report.gates,summary:s}));
  if (!report.accepted) process.exitCode = 1;
}
main().catch(error => {console.error(error);process.exitCode=1;});
