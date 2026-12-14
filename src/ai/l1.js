// The rules engine supplies every legal candidate in stable slot/color order.
// Inspect only candidate types. Keep the first candidate within each branch.
function chooseL1Action(actions) {
  if (!actions.length) return { action: null, reason: "no-decision", ruleId: "L1.empty" };
  const first = new Map();
  for (const action of actions) {
    if (!first.has(action.type)) first.set(action.type, action);
  }
  let action;
  if (first.has("return")) action = first.get("return");
  else if (first.has("buy")) action = first.get("buy");
  else if (first.has("evolve")) action = first.get("evolve");
  else if (first.has("reserve")) action = first.get("reserve");
  else if (first.has("reserveMaster")) action = first.get("reserveMaster");
  else if (first.has("take3")) action = first.get("take3");
  else if (first.has("take2")) action = first.get("take2");
  else if (first.has("end")) action = first.get("end");
  else if (first.has("skip")) action = first.get("skip");
  else return { action: actions[0], reason: "first-legal", ruleId: "L1.default" };
  return { action, reason: "first-legal", ruleId: "L1." + action.type };
}
