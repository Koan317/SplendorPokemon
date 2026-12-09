const test = require("node:test");
const assert = require("node:assert/strict");
const {measure} = require("./l6-lower-ranks.cjs");

test("ranks four through six use only their own replies, preserve ties and score mixed winner pairs", () => {
  const options = [1,2,3,4,5,6].map((id,i)=>({
    id,shallow:1-i/10,after:i===5 ? 1 : 0.1,reply:i===0 ? null : "buy",
    terminal:false,winners:{fixed:i===5 ? 0 : 1}
  }));
  const row = {seed:123,seat:0,options};
  const result = measure([row],"fixed",true);
  assert.equal(result.rescues,1);
  assert.equal(result.informativePairs,2);
  assert.equal(result.beforeCredit,0);
  assert.equal(result.afterCredit,2);
  assert.equal(measure([row],"fixed",false).changed,0);
  options[4].reply = null;
  assert.equal(measure([row],"fixed",true).incomplete,1);
  options[4].terminal = true;
  options[3].after = 1;
  const tie = measure([row],"fixed",true);
  assert.equal(tie.changed,0);
  assert.equal(tie.afterCredit,1.5);
});

test("fresh opening seats, action budgets and all continuation labels reconcile", () => {
  const report = require("./l6-lower-ranks.json");
  const previous = require("./l6-pruning-pairs.json");
  const priorSeeds = new Set([...Object.values(require("../training/l6-local/report.json").seeds).flat(),
    ...Object.values(require("../training/l6-pilot/report.json").splits).flat(),...previous.ordinarySeeds,
    ...require("./l6-adaptive-matches.json").groups.map(g=>g.seed),...require("./l6-third-matches.json").groups.map(g=>g.seed)]);
  assert.equal(new Set(report.seeds).size,48);
  assert.ok(report.seeds.every(s=>!priorSeeds.has(s)));
  assert.equal(report.modelHash,require("./l6-third-matches.json").modelHash);
  for (const [i,seed] of report.seeds.entries()) {
    const opening = report.rows.filter(r=>r.seed===seed);
    assert.deepEqual(opening.map(r=>[r.source,r.seat,r.turn]),[
      ["fresh",0,1+i%6],["fresh",1,1+(i+3)%6]]);
  }
  for (const row of report.rows.filter(r=>r.options)) {
    assert.equal(row.width,6);
    assert.equal(new Set(row.options.map(o=>o.id)).size,6);
    const original = previous.rows.find(r=>r.seed===row.seed && r.seat===row.seat);
    for (const [i,o] of row.options.entries()) {
      if (i) assert.ok(row.options[i-1].shallow>=o.shallow);
      assert.ok(o.depth>0 && o.depth<=8);
      for (const name of ["fixed","adaptive"]) {
        assert.ok([0,1].includes(o.winners[name]));
        if (original && o.id===original.fixedId) assert.equal(o.winners[name],original.finals[name].fixed);
        if (original && o.id===original.adaptiveId) assert.equal(o.winners[name],original.finals[name].adaptive);
      }
    }
  }
  for (const {source,lowerOnly,policy,...summary} of report.summary) {
    assert.deepEqual(summary,measure(report.rows.filter(r=>r.source===source),policy,lowerOnly));
  }
});
