// Run from the offerlab directory with Node 18 or newer.
const fs = require('node:fs'), vm=require('node:vm'), assert=require('node:assert/strict');
const data=require('./summary.json'), {estimate,observed,compare,metric,choose}=require('./engine.js');
const near=(x,y)=>assert(Math.abs(x-y)<1e-10, x+' vs '+y);
assert.equal(data.length,8);
assert.deepEqual(observed(data).map(a=>[a.n,a.orders,a.cents]),[[21306,122,1390833],[21307,267,3031169],[21387,189,2303811]]);
for(const part of ['train','test']) assert.equal(data.flatMap(g=>g[part]).reduce((s,c)=>s+c.n,0),32000);
near(metric({n:2,cents:300,squares:50000},'spend').variance,.25);
assert.throws(()=>estimate(data,NaN,0,1));
assert.throws(()=>estimate(data,.4,-1,1));
assert.equal(choose(data[0].train,0,0),0);
const run=(margin,cost)=>[0,1,2,3].map(mode=>estimate(data,margin,cost,mode));
const baseline=run(.4,.02);
near(baseline[1].net,.28775731836388);
near(baseline[3].net,.1957948599106724);
near(compare(data,baseline[1],baseline[3],.4).lo,-.017075840081752447);
assert.deepEqual(baseline[3].details.map(d=>d.arm),[1,2,1,1,1,1,2,2]);
const altered=JSON.parse(JSON.stringify(data));
for(const group of altered)group.test.reverse();
assert.deepEqual(estimate(altered,.4,.02,3).details.map(d=>d.arm),baseline[3].details.map(d=>d.arm));
console.log('PASS arm totals, fixed split, reference effects, training isolation and inputs');
let n=0;
for(const m of [0,.1,.4,.75,1]){
 for(let cost=0; cost<=100; cost++){
  const p=run(m,cost/100);
  for(const a of p){
   assert(a.lo<=a.net && a.net<=a.hi && a.share>=0 && a.share<=1.0000001);
   near(a.net,m*a.spend-(cost/100)*a.share);
   for(const b of p){
    const d=compare(data,a,b,m), reverse=compare(data,b,a,m);
    near(d.lo,-reverse.hi);near(d.net,-reverse.net);
    if(a===b)near(d.hi,0);
    if(b.mode===0){ near(d.lo,a.lo);near(d.hi,a.hi); }
   }
  }
  n++;
 }
}
console.log('PASS '+n+' scenarios across all 16 ordered comparisons, including no-send and ties');
const html=fs.readFileSync('OfferLab.html','utf8'), nodes={};
for(const [,id] of html.matchAll(/ id="([\w-]+)"/g))nodes[id]={};
const tabs=['decision','experiment','groups'].map(view=>({dataset:{view},setAttribute(k,v){this[k]=v}}));
const init={margin:40,cost:2,audience:10000};
for(const [id,value] of Object.entries(init))nodes[id].value=value;
const ctx=vm.createContext({document:{getElementById:id=>nodes[id],querySelectorAll:()=>tabs}});
const js=code=>vm.runInContext(code,ctx);
js(html.split('<script>')[1].split('</script>')[0]);
assert.equal(js('JSON.stringify(groups)'),JSON.stringify(data));
assert(nodes.hero.innerHTML.includes('$2,878'));assert(nodes.contrast.innerHTML.includes('$920'));
assert.equal((nodes.segments.innerHTML.match(/<tbody>[\s\S]*<\/tbody>/)[0].match(/<tr>/g)||[]).length,8);
assert(!html.includes('<script src='));
for (const btn of tabs) {btn.onclick();assert.equal(nodes[btn.dataset.view].hidden,false)}
nodes.margin.value=0;nodes.margin.oninput();assert(nodes.hero.innerHTML.includes('Hold the campaign'));
nodes.cost.value=100;nodes.cost.oninput();assert(nodes.estimates.innerHTML.includes('No sends'));
nodes.reset.onclick();nodes.audience.value=100000;nodes.audience.oninput();assert(nodes.hero.innerHTML.includes('$28,776'));
nodes.left.value=3;nodes.left.oninput();assert(nodes.contrast.innerHTML.includes('same modeled value'));
assert(js('brief()').includes('100,000'));assert(!/NaN|undefined/.test(js('brief()')));
console.log('PASS bundled application logic, navigation, sliders, contrasts and brief contents');
