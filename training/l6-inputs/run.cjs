// Separate entry and output namespace; use the same stage gates and recovery.
const {main} = require("../l6-value/run.cjs");
if (require.main===module) main(process.argv.slice(2),true).catch(error=>{
  console.error(error);
  process.exitCode = 1;
});
