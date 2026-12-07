import {spawn} from 'node:child_process';
import {existsSync} from 'node:fs';
import {homedir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

const error=(message,status=409)=>Object.assign(new Error(message),{status});
const median=a=>{const b=[...a].sort((x,y)=>x-y),m=Math.floor(b.length/2);return b.length%2?b[m]:(b[m-1]+b[m])/2;};
export function phWindow(rows,now=Date.now()){
 const origin=Math.floor(now/300000)*300000,start=origin-180*60000;
 const minutes=Array.from({length:180},()=>[]);
 for(const p of rows){
  const t=+new Date(p.observedAt);if(!Number.isFinite(t)||t<start||t>=origin)continue;
  if(p.quality!=='valid'||typeof p.value!=='number'||!Number.isFinite(p.value)||p.value<0||p.value>14)throw error('Dữ liệu pH không hợp lệ. Kiểm tra cảm biến và hiệu chuẩn.');
  minutes[Math.floor((t-start)/60000)].push(p.value);
 }
 const values=[];
 for(let i=0;i<180;i+=5){
  const bin=minutes.slice(i,i+5).filter(a=>a.length);
  if(bin.length<4)throw error('Cần đủ 36 ô pH 5 phút liên tục trong 3 giờ vừa hoàn tất, mỗi ô có ít nhất 4 phút đo hợp lệ. Không nội suy dữ liệu thiếu.');
  if(median(bin.map(a=>Math.max(...a)-Math.min(...a)))>2)throw error('Dữ liệu pH nhiễu quá lớn. Kiểm tra cảm biến.');
  values.push(median(bin.map(median)));
 }
 return {origin,values,sampleCount:minutes.reduce((n,a)=>n+a.length,0)};
}

export function inferPh(values){
 const bundled=join(homedir(),'miniconda3','envs','ddos_detection',process.platform==='win32'?'python.exe':'bin/python');
 const python=process.env.FORECAST_PYTHON||(existsSync(bundled)?bundled:'python');
 return new Promise((resolve,reject)=>{
  const child=spawn(python,['-B',fileURLToPath(new URL('../ml/ph_lstm/infer.py',import.meta.url))],{stdio:['pipe','pipe','pipe'],windowsHide:true});
  let out='',settled=false;
  const finish=(e,value)=>{if(settled)return;settled=true;clearTimeout(timer);e?reject(e):resolve(value);};
  const timer=setTimeout(()=>{child.kill();finish(error('LSTM pH quá thời gian xử lý.',503));},20000);
  child.on('error',()=>finish(error('Không khởi động được Python LSTM pH. Kiểm tra FORECAST_PYTHON.',503)));
  child.stdin.on('error',()=>{});child.stderr.on('data',()=>{});
  child.stdout.on('data',b=>{out+=b;if(out.length>32768){child.kill();finish(error('Phản hồi LSTM pH không hợp lệ.',503));}});
  child.on('close',code=>{try{const p=JSON.parse(out);if(code!==0||p.model!=='ph-real-L180-seed17'||!Array.isArray(p.values)||p.values.length!==3||!p.values.every(Number.isFinite))throw Error();finish(null,p);}catch{finish(error('Không thể chạy LSTM pH. Kiểm tra Python, thư viện và tệp mô hình.',503));}});
  child.stdin.end(JSON.stringify({values}));
 });
}

export function createPhForecastService(store,predict=inferPh){
 let cache=null,busy=false;
 return async function forecast(now=Date.now()){
  const rows=await store.history('ph',now-185*60000,now,50000);
  if(rows.length>=50000)throw error('Dữ liệu pH vượt giới hạn truy vấn; chưa thể bảo đảm cửa sổ đầy đủ.');
  const w=phWindow(rows,now),key=JSON.stringify([w.origin,w.values]);
  if(cache?.key===key)return {...cache.value,sampleCount:w.sampleCount};
  if(busy)throw error('Đang chạy dự báo LSTM pH. Thử lại sau.',429);
  busy=true;
  try{
   const p=await predict(w.values);
   const value={model:p.model,metric:'ph',experimental:true,lookbackMinutes:180,stepMinutes:5,inputPoints:36,issuedAt:new Date(now),dataEnd:new Date(w.origin),sampleCount:w.sampleCount,
    forecasts:p.values.map((value,i)=>({horizonMinutes:[15,30,60][i],targetAt:new Date(w.origin+[15,30,60][i]*60000),value})),
    warning:'LSTM pH thử nghiệm trên dữ liệu nguồn đã lọc; chưa kiểm chứng tại ao thật. Không tái tạo bộ lọc hồi cứu của thí nghiệm trong thời gian thực. Không tự điều khiển thiết bị.'};
   cache={key,value};return value;
  }finally{busy=false;}
 };
}
