const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const {evaluate} = require("./p5-matches.cjs");
const candidate = require("../training/p5-outlook/l4.json");
const base = require("../training/p4-paired/l3.json");
const digest = value => createHash("sha256").update(JSON.stringify(value)).digest("hex");

async function main() {
  const acceptance = process.argv.includes("--acceptance");
  const previous = process.argv.includes("--previous");
  if (acceptance && previous) throw Error("The previous candidate can only be compared on development seeds");
  if (acceptance) {
    const development = require("./p5-outlook-development.json");
    const s = development.summary;
    if (!s.completed || !s.changedPairs || s.ownDelta.mean < 0 || s.targetDelta.mean >= 0 ||
      development.modelHashes[0] !== digest(base) || development.modelHashes[1] !== digest(candidate)) {
      throw Error("Candidate has no matching positive full-game development result");
    }
  }
  const model = previous ? require("../training/p5-intervention/l4.json") : candidate;
  const report = await evaluate(acceptance ? 57000 : 56000,64,model);
  const s = report.summary;
  report.gates = {complete:s.completed,own:s.ownDelta.ci95[0]>=0,target:s.targetDelta.mean<0};
  report.accepted = acceptance && Object.values(report.gates).every(Boolean);
  const file = acceptance ? "p5-outlook-acceptance.json" : previous ? "p5-previous-development.json" : "p5-outlook-development.json";
  fs.writeFileSync(path.join(__dirname,file),JSON.stringify(report)+"\n");
  console.log(JSON.stringify({gates:report.gates,summary:s}));
  if (!s.completed || (acceptance && !report.accepted)) process.exitCode = 1;
}
main().catch(error => {console.error(error);process.exitCode=1;});
