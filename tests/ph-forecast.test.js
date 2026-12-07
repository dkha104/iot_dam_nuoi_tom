import test from 'node:test';
import assert from 'node:assert/strict';
const now=Date.UTC(2026,11,7,12);
const rows=Array.from({length:180},(_,i)=>({observedAt:new Date(now-(180-i)*60000+5000),value:8,quality:'valid'}));
const module=await import('../src/ph-forecast.js');

test('pH uses median of minute medians and completed five-minute bins',()=>{
 assert.equal(typeof module.phWindow,'function');
 const extra=Array.from({length:20},(_,i)=>({...rows[0],observedAt:new Date(+rows[0].observedAt+i),value:9}));
 const w=module.phWindow([...rows,...extra,{observedAt:new Date(now+1000),value:99}],now+120000);
 assert.equal(w.origin,now);assert.equal(w.values.length,36);assert.equal(w.values[0],8);
});
test('pH rejects stale, insufficient, invalid and incomplete history',()=>{
 assert.equal(typeof module.phWindow,'function');
 for(const input of [rows.slice(2),rows.slice(5),rows.map((p,i)=>i===20?{...p,value:15}:p),rows.map((p,i)=>i===20?{...p,quality:'invalid'}:p)])assert.throws(()=>module.phWindow(input,now));
 assert.throws(()=>module.phWindow(rows,now+300000));
 assert.equal(module.phWindow(rows.filter((_,i)=>i!==0),now).values.length,36);
});
test('pH service is read-only, aligns horizons, caches and refreshes changed history',async()=>{
 assert.equal(typeof module.createPhForecastService,'function');
 let calls=0,input=rows;
 const service=module.createPhForecastService({history:async(metric)=>{assert.equal(metric,'ph');return input;}},async v=>{calls++;assert.equal(v.length,36);return {model:'fixture',values:[8,8.1,8.2]};});
 const a=await service(now);await service(now+10000);assert.equal(calls,1);
 assert.equal(a.metric,'ph');assert.equal(a.inputPoints,36);assert.equal(+a.forecasts[0].targetAt,now+15*60000);
 input=rows.map(p=>({...p,value:8.2}));await service(now);assert.equal(calls,2);
 const truncated=module.createPhForecastService({history:async()=>Array(50000).fill(rows[0])});await assert.rejects(()=>truncated(now),/giới hạn/);
});
test('packaged pH checkpoint returns three finite forecasts',async()=>{
 assert.equal(typeof module.inferPh,'function');
 const p=await module.inferPh(Array(36).fill(8));assert.equal(p.model,'ph-real-L180-seed17');assert.equal(p.values.length,3);assert.ok(p.values.every(Number.isFinite));
});
test('pH prevents concurrent inference and recovers after a failed inference',async()=>{
 let reject,attempts=0;
 const service=module.createPhForecastService({history:async()=>rows},()=>{attempts++;return attempts===1?new Promise((resolve,r)=>{reject=r;}):Promise.resolve({model:'fixture',values:[8,8,8]});});
 const first=service(now);await new Promise(resolve=>setImmediate(resolve));
 await assert.rejects(()=>service(now),e=>e.status===429);
 reject(Error('fixture failure'));await assert.rejects(()=>first,/fixture failure/);
 assert.equal((await service(now)).forecasts.length,3);
});
