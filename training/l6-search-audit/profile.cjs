const {createHash}=require("node:crypto");

// Scope: exact game rules only. Preserve every ordered array, including hidden
// decks and the ordering of payable evolution bases. Policies can read history.
function stateKey(board) {
  const {history,historyComplete,revision,createdAt,sessionEndedAt,...state}=board;
  const canonical=JSON.stringify(state,(_,value)=>{
    if (!value || typeof value!=="object" || Array.isArray(value)) return value;
    return Object.fromEntries(Object.keys(value).sort().map(k=>[k,value[k]]));
  });
  return createHash("sha256").update(canonical).digest("hex");
}

function createProfile() {
  const states=new Set(),contexts=new Set();
  let visits=0,terminal=0,repeatedLiveContext=0;
  return {
    visit(board,remaining,turns,plies) {
      visits++;
      if (board.victoryResolved) terminal++;
      const state=stateKey(board), context=[state,remaining,turns,plies].join("/");
      if (!board.victoryResolved && contexts.has(context)) repeatedLiveContext++;
      states.add(state);contexts.add(context);
    },
    result:()=>({visits,terminal,uniqueStates:states.size,uniqueContexts:contexts.size,repeatedLiveContext})
  };
}
module.exports={stateKey,createProfile};
