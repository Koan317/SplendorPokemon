const assert = require("node:assert/strict");
const {compare} = require("../l6-selfplay/report.cjs");
const {update,digest} = require("../l6-routes/learning.cjs");
const {thresholds} = require("./plan.cjs");
const attribution = require("../l6-attribution/report.cjs");

function costs(lines) {
  const ms = lines.flatMap(l=>l.ms).sort((a,b)=>a-b);
  return {multi:ms.length,cpuUs:lines.reduce((n,l)=>n+l.cpu,0),
    meanMs:ms.length?ms.reduce((a,b)=>a+b,0)/ms.length:null,
    p95Ms:ms[Math.ceil(ms.length*.95)-1]??null};
}

function report({jobs,config,models},rows) {
  assert.ok(jobs.length>=rows.length);
  let last = -1;
  for (const row of rows) {
    assert.ok(row.index>last && jobs[row.index],"Expected distinct rows in schedule order");
    last = row.index;
    for (const [k,v] of Object.entries(jobs[row.index])) assert.deepEqual(row[k],v);
  }
  const {kind,profile} = config;
  const result = {kind,profile,completed:rows.length,planned:jobs.length,
    status:rows.length===jobs.length?"complete":"paused",quality:"NOT RUN"};
  if (result.status!=="complete") return result;
  if (kind==="train") {
    const candidate = update(models.parent,rows);
    return {...result,costs:costs(rows),candidate,sha256:digest(candidate)};
  }
  result.costs = Object.fromEntries(jobs[0].arms.map(k=>[k,costs(rows.map(r=>r.results[k]))]));
  if (kind==="attribution") {
    result.timingSource = {base:"batch26",both:"batch27",rank:"current",leaf:"current"};
    if (profile==="formal") result.rounds = attribution.analyze(rows);
    return result;
  }
  const dev = kind==="dev", formal = profile==="formal";
  function contrast(a,b) {
    const byOpponent = {};
    for (const o of config.opponents) byOpponent[o] = compare(rows.filter(r=>r.opponent===o),a,b);
    return {pooled:compare(rows,a,b),byOpponent};
  }
  const tracks = result.tracks = {};
  for (const name of config.tracks) {
    const search = name==="search";
    const refs = search ? (dev?["parentSearch"]:["initialSearch","frozen"]) : [dev?"parent":"initial"];
    const comparisons = Object.fromEntries(refs.map(k=>[k,contrast(search?"searched":"next",k)]));
    const track = tracks[name] = {comparisons};
    if (dev && search) track.guard = contrast("next","initial");
    if (search && !dev) {
      track.identicalControls = rows.filter(({results:r})=>
        r.initialSearch.moves.length===r.frozen.moves.length &&
        r.initialSearch.moves.every((id,i)=>r.frozen.moves[i]===id)).length;
    }
    if (!formal) continue;
    if (dev) {
      const main = comparisons[refs[0]];
      track.promote = main.pooled.gain.mean>=thresholds.promote &&
        Object.values(main.byOpponent).every(c=>c.gain.mean>=-thresholds.regress) &&
        (!search || track.guard.pooled.gain.mean>=-thresholds.guard);
    } else {
      track.passed = Object.values(comparisons).every(({pooled:{gain}})=>
        gain.mean>=thresholds.gain && gain.ci95?.[0]>0);
      result.quality = track.passed?"PASS":"FAIL";
    }
  }
  return result;
}

function summary(r) {
  const lines = ["# P5 离线 L6 · "+r.kind,"",r.profile+" · "+r.status+" · "+r.completed+"/"+r.planned,
    "独立质量验收 "+r.quality];
  if (r.profile==="smoke") lines.push("仅工程冒烟。");
  if (r.kind==="attribution") {
    if (r.status==="complete") lines.push(attribution.describe(r));
    return lines.join("\n")+"\n";
  }
  if (r.sha256) lines.push("更新后快照 "+r.sha256);
  const pct = n=>(100*n).toFixed(2);
  for (const [name,t] of Object.entries(r.tracks??{})) {
    lines.push("","## "+name);
    if ("promote" in t) lines.push(t.promote?"开发晋级":"开发未晋级");
    for (const {pooled:c} of [...Object.values(t.comparisons),...(t.guard?[t.guard]:[])]) {
      lines.push("",c.after+" 对 "+c.before+" 合并净差 "+pct(c.gain.mean)+" 个百分点，"+
        (c.gain.ci95?"95% 区间 ["+c.gain.ci95.map(pct).join(", ")+"]":"独立洗牌不足")+
        "，挽回 "+c.rescued+" 胜，丢 "+c.lost+" 胜。");
    }
    if ("identicalControls" in t) lines.push("两对照走法相同 "+t.identicalControls+"/"+r.completed+"，共享对局不重复计证。");
  }
  return lines.join("\n")+"\n";
}
module.exports = {report,summary};
