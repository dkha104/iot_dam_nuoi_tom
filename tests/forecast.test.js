import test from 'node:test';
import assert from 'node:assert/strict';
import {minuteWindow,createForecastService,infer} from '../src/forecast.js';
const now=Date.UTC(2026,11,6,12),rows=Array.from({length:181},(_,i)=>({observedAt:new Date(now-(181-i)*60000+5000),value:25}));
test('completed minutes; reject gaps, stale data, within-minute jumps',()=>{
 assert.equal(minuteWindow(rows,now).values.length,181);
 assert.throws(()=>minuteWindow(rows.slice(1),now),/181/);
 assert.throws(()=>minuteWindow(rows,now+60000),/181/);
 assert.throws(()=>minuteWindow(rows.slice(-61),now),/181/);
 assert.throws(()=>minuteWindow([...rows,{...rows[0],value:26}],now),/quá lớn/);
});
test('forecast read-only, target alignment and cache',async()=>{
 let calls=0;const service=createForecastService({history:async(metric,start,end)=>{assert.equal(metric,'temp');assert.ok(start<=now-181*60000);return rows.filter(r=>+r.observedAt>=start&&+r.observedAt<end);}},async(values)=>{assert.equal(values.length,181);calls++;return{model:'fixture',values:[25,25,25]};});
 const a=await service(now);await service(now);assert.equal(calls,1);
 assert.equal(+a.forecasts[0].targetAt,now+15*60000);assert.equal(a.experimental,true);
});
test('packaged CPU model returns finite three-horizon forecast',async()=>{
 const service=createForecastService({history:async()=>rows});
 const response=await service(now);assert.equal(response.lookbackMinutes,180);assert.equal(response.inputPoints,181);
 const p=await infer(Array(181).fill(25));assert.equal(p.values.length,3);assert.ok(p.values.every(Number.isFinite));
 assert.equal(p.model,'temperature-180-common-seed17');
 assert.deepEqual(response.forecasts.map(f=>f.value),p.values);
});
test('a gap near the beginning of the 180-minute window prevents inference',async()=>{
 let ran=false;const service=createForecastService({history:async()=>rows.filter((_,i)=>i!==10)},async()=>{ran=true;});
 await assert.rejects(()=>service(now),/181/);assert.equal(ran,false);
});
test('current incomplete minute is excluded and minute medians remain chronological',()=>{
 const input=rows.map((r,i)=>({...r,value:25+i/1000}));
 input.push({...input[0],value:25.2},{observedAt:new Date(now+1000),value:70});
 const w=minuteWindow(input.reverse(),now+20000);
 assert.equal(w.values[0],25.1);assert.equal(w.values.at(-1),25.18);assert.equal(w.origin,now);
});
