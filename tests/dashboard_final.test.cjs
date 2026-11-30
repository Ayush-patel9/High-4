const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');
const root=path.resolve(__dirname,'..');
const elements=new Map();
class Element{
  constructor(){this.value='';this.innerHTML='';this.textContent='';this.listeners={};this.options=[];}
  add(o){this.options.push(o);if(!this.value)this.value=o.value;}
  addEventListener(k,v){this.listeners[k]=v;}
  click(){this.clicked=true;}
}
const get=id=>{if(!elements.has(id))elements.set(id,new Element());return elements.get(id);};
get('dataset').value='m5';get('split').value='test';get('group').value='volume';
let downloads=0;
const context={window:{},document:{getElementById:get,createElement:()=>new Element()},
 Option:function(text,value){return {text,value};},Blob,URL:{createObjectURL:()=>{downloads++;return 'blob:test';},revokeObjectURL:()=>{}},setTimeout:fn=>fn(),console};
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(root,'dashboard/final-data.js'),'utf8'),context);
vm.runInContext(fs.readFileSync(path.join(root,'dashboard/final.js'),'utf8'),context);
let cases=0;
for(const dataset of ['m5','favorita'])for(const split of ['test','validation','training_sample']){
 for(const model of Object.keys(context.window.HIGH4_FINAL.datasets[dataset].models))for(const group of ['volume','sparsity','store_id']){
  get('dataset').value=dataset;get('split').value=split;get('model').value=model;get('group').value=group;
  get('dataset').listeners.change();
  const score=context.window.HIGH4_FINAL.datasets[dataset].models[model].splits[split];
  assert.ok(get('metrics').innerHTML.includes((100*score.wape).toFixed(2)+'%'));
  assert.ok(get('context').textContent.includes('250,000'));
  assert.ok(get('comparison').innerHTML.includes('Histogram Gradient Boosting'));
  assert.ok(!get('comparison').innerHTML.includes('NaN'));
  assert.ok(!get('efficiency-table').innerHTML.includes('undefined'));
  if(split!=='training_sample')assert.ok(get('chart').innerHTML.includes('<svg'));
  cases++;
 }
 get('download').listeners.click();
}
assert.equal(cases,144);assert.equal(downloads,6);
console.log(`Final dashboard: ${cases} dataset/partition/model/group combinations and six CSV exports passed.`);
