// Standardized ridge regression on paired differences in terminal wins.
function fitAdvantage(records) {
  const n = records.length, k = records[0].x.length;
  const mean = Array(k).fill(0), spread = Array(k).fill(0);
  for (const {x} of records) for (let j=1; j<k; j++) mean[j] += x[j]/n;
  for (const {x} of records) for (let j=1; j<k; j++) spread[j] += (x[j]-mean[j])**2/n;
  const scale = spread.map(v => Math.sqrt(v) || 1);
  const data = records.map(r => ({x:r.x.map((v,j) => (v-mean[j])/scale[j]), target:r.fullWin-r.blindWin}));
  const w = Array(k).fill(0);
  for (let epoch=0; epoch<150; epoch++) {
    const gradient = w.map((v,j) => j ? 0.04*v : 0);
    for (const {x,target} of data) {
      const error = x.reduce((s,v,j) => s+v*w[j],0)-target;
      for (let j=0; j<k; j++) gradient[j] += error*x[j]/n;
    }
    for (let j=0; j<k; j++) w[j] -= 0.1*gradient[j];
  }
  const weights = w.map((v,j) => v/scale[j]);
  weights[0] -= mean.reduce((s,v,j) => s+v*weights[j],0);
  return weights;
}

module.exports = {fitAdvantage};
