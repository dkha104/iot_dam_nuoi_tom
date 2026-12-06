import test from 'node:test';
import assert from 'node:assert/strict';
import {minuteWindow,createForecastService,infer} from '../src/forecast.js';
const now=Date.UTC(2026,11,6,12),rows=Array.from({length:61},(_,i)=>({observedAt:new Date(now-(61-i)*60000+5000),value:25}));
test('completed minutes; reject gaps, stale data, within-minute jumps',()=>{
 assert.equal(minuteWindow(rows,now).values.length,61);
 assert.throws(()=>minuteWindow(rows.slice(1),now),/61 phút/);
 assert.throws(()=>minuteWindow(rows,now+60000),/61 phút/);
 assert.throws(()=>minuteWindow([...rows,{...rows[0],value:26}],now),/quá lớn/);
});
test('forecast read-only, target alignment and cache',async()=>{
 let calls=0;const service=createForecastService({history:async()=>rows},async()=>{calls++;return{model:'fixture',values:[25,25,25]};});
 const a=await service(now);await service(now);assert.equal(calls,1);
 assert.equal(+a.forecasts[0].targetAt,now+15*60000);assert.equal(a.experimental,true);
});
test('packaged CPU model returns finite three-horizon forecast',async()=>{
 const p=await infer(Array(61).fill(25));assert.equal(p.values.length,3);assert.ok(p.values.every(Number.isFinite));
});
