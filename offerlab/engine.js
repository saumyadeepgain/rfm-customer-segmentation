'use strict';
// Order is fixed throughout the pipeline. Only arithmetic on aggregate cells is needed.
const labels = ['No email', 'Men’s edit', 'Women’s edit', 'Targeted mix'];
const z6 = 2.638257273476751; // Two-sided Bonferroni for all six pairwise comparisons
const total = cells => cells.reduce((n, cell) => n + cell.n, 0);
const pool = cells => Object.fromEntries(['n','visits','orders','cents','squares'].map(
  key => [key, cells.reduce((s, row) => s + row[key], 0)]
));
function metric(cell, field) {
  const n = cell.n;
  if (n < 2) throw Error('Insufficient sample');
  const spend = field === 'spend';
  const sum = spend ? cell.cents / 100 : cell[field];
  const ss = spend ? cell.squares / 10000 : sum;
  const mean = sum / n;
  return {mean, variance: Math.max(0, ss - mean * sum) / (n * (n - 1))};
}
function lift(cells, choice, field='spend') {
  if (!choice) return {value:0, variance:0};
  const base = metric(cells[0], field), arm = metric(cells[choice], field);
  return {value:arm.mean-base.mean, variance:arm.variance+base.variance};
}
function choose(train, margin, cost) {
  let selected = 0, best = 0;
  for (const arm of [1,2]) {
    const gain = margin * lift(train, arm).value - cost;
    if (gain > best) { selected = arm; best = gain; }
  }
  return selected;
}
function estimate(groups, margin, cost, mode) {
  if (![margin,cost].every(Number.isFinite) || margin<0 || margin>1 || cost<0 ||
      ![0,1,2,3].includes(mode)) throw Error('Invalid assumptions');
  const n = groups.reduce((s,g) => s + total(g.test), 0);
  const details = groups.map(g => {
    const arm = mode===3 ? choose(g.train, margin, cost) : mode;
    const diff = lift(g.test, arm);
    const size = total(g.test);
    return {arm, size, weight:size/n, spend:diff.value, variance:diff.variance,
            net:arm ? margin * diff.value - cost : 0};
  });
  const average = fn => details.reduce((s,d) => s + d.weight * fn(d),0);
  const share = average(d => Number(d.arm>0));
  const spend = average(d => d.spend);
  const net = average(d => d.net);
  const se = margin * Math.sqrt(average(d => d.weight*d.variance));
  return {mode,n,share,spend,net,se,lo:net-z6*se,hi:net+z6*se,
          breakEven:share ? margin*spend/share : null, details};
}
function observed(groups) {
  return [0,1,2].map(i => pool(groups.flatMap(g => [g.train[i],g.test[i]])));
}
function describe(i) {
  return [(i&4)?'7–12 mo':'1–6 mo',(i&2)?'$200+':'Under $200',(i&1)?'New':'Existing'];
}
if (typeof module !== 'undefined') module.exports = {metric, lift, choose, estimate, observed, describe, compare};

// Compare policies on the same holdout. The shared control cancels in every cell.
function compare(groups, left, right, margin) {
  let variance = 0;
  for (const [i, g] of groups.entries()) {
    const a = left.details[i], b = right.details[i];
    if (a.arm === b.arm) continue;
    variance += a.weight ** 2 * (metric(g.test[a.arm], 'spend').variance +
                               metric(g.test[b.arm], 'spend').variance);
  }
  const net = left.net - right.net;
  const delta = z6 * margin * Math.sqrt(variance);
  return {net, lo:net-delta, hi:net+delta};
}
