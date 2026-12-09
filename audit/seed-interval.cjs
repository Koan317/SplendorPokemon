const {randomSource} = require("../training/random-legal.cjs");

// Each value is one deck's seat-averaged result or paired difference.
function interval(values) {
  const random = randomSource(317);
  const means = [];
  for (let sample=0; sample<5000; sample++) {
    let sum = 0;
    for (let j=0; j<values.length; j++) sum += values[Math.floor(random()*values.length)];
    means.push(sum/values.length);
  }
  means.sort((a,b) => a-b);
  return [means[124],means[4874]];
}
module.exports = {interval};
