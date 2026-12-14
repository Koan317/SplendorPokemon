// The standard model retains its full public view. The auxiliary L2 model
// receives exactly its own view, including no opponent or history fields.
function createAdjustedL3(scoreL3,scoreL2,percent) {
  if (!Number.isInteger(percent) || percent<0 || percent>=100) throw new RangeError("Invalid L2 share");
  return input=>{
    if (input.difficulty!==2) throw new RangeError("Expected L3 input");
    const standard = scoreL3(input);
    if (!percent) return standard;
    const {players,history,historyComplete,...publicState} = input.observation;
    const simple = scoreL2({...input,difficulty:1,observation:{
      ...publicState,players:players.filter(p=>p.isSelf)
    }});
    if (standard.length!==input.actions.length || simple.length!==standard.length) {
      throw new RangeError("Missing action scores");
    }
    return standard.map(({id,value},i)=>{
      if (id!==input.actions[i].id || simple[i].id!==id ||
          !Number.isFinite(value) || !Number.isFinite(simple[i].value)) {
        throw new RangeError("Invalid action scores");
      }
      return {id,value:((100-percent)*value+percent*simple[i].value)/100};
    });
  };
}

if (typeof module!=="undefined") module.exports = {createAdjustedL3};
