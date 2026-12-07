import {spawn} from 'node:child_process';
import {existsSync} from 'node:fs';
import {homedir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

const error=(message,status=409)=>Object.assign(new Error(message),{status});
const INPUT_POINTS=181;
export function minuteWindow(rows,now=Date.now()) {
  const origin=Math.floor(now/60000)*60000,start=origin-INPUT_POINTS*60000,buckets=Array.from({length:INPUT_POINTS},()=>[]);
  for(const row of rows){const t=+new Date(row.observedAt);if(!Number.isFinite(t)||t<start||t>=origin)continue;
    if(typeof row.value!=='number'||!Number.isFinite(row.value)||row.value< -10||row.value>80)throw error('Dữ liệu nhiệt độ không hợp lệ.');
    buckets[Math.floor((t-start)/60000)].push(row.value);
  }
  if(buckets.some(b=>!b.length))throw error('Cần đủ 181 điểm nhiệt độ theo phút liên tục vừa hoàn tất cho lịch sử 180 phút; không nội suy các phút thiếu.');
  const values=buckets.map(b=>{b.sort((a,c)=>a-c);if(b.at(-1)-b[0]>=.5)throw error('Biến động trong một phút quá lớn so với dữ liệu mô hình đã học.');const m=Math.floor(b.length/2);return b.length%2?b[m]:(b[m-1]+b[m])/2;});
  return {origin,values,sampleCount:buckets.reduce((n,b)=>n+b.length,0)};
}

export function infer(values){
  const bundled=join(homedir(),'miniconda3','envs','ddos_detection',process.platform==='win32'?'python.exe':'bin/python');
  const python=process.env.FORECAST_PYTHON||(existsSync(bundled)?bundled:'python');
  return new Promise((resolve,reject)=>{
    const child=spawn(python,['-B',fileURLToPath(new URL('../ml/temperature_180_seed17/infer.py',import.meta.url))],{stdio:['pipe','pipe','pipe'],windowsHide:true});
    let out='',settled=false;
    const finish=(e,value)=>{if(settled)return;settled=true;clearTimeout(timer);e?reject(e):resolve(value);};
    const timer=setTimeout(()=>{child.kill();finish(error('LSTM quá thời gian xử lý.',503));},20000);
    child.on('error',()=>finish(error('Không khởi động được Python LSTM. Kiểm tra FORECAST_PYTHON và thư viện.',503)));
    child.stdin.on('error',()=>{});child.stderr.on('data',()=>{});
    child.stdout.on('data',b=>{out+=b;if(out.length>32768){child.kill();finish(error('Phản hồi LSTM không hợp lệ.',503));}});
    child.on('close',code=>{try{if(code!==0)throw Error();const data=JSON.parse(out);if(!Array.isArray(data.values)||data.values.length!==3||!data.values.every(Number.isFinite))throw Error();finish(null,data);}catch{finish(error('Không thể chạy mô hình LSTM. Kiểm tra môi trường Python và tệp mô hình.',503));}});
    child.stdin.end(JSON.stringify({values}));
  });
}

export function createForecastService(store,predict=infer){
  let cache=null,busy=false;
  return async function forecast(now=Date.now()){
    const rows=await store.history('temp',now-(INPUT_POINTS+2)*60000,now,50000);
    if(rows.length>=50000)throw error('Dữ liệu vượt giới hạn truy vấn; chưa thể bảo đảm cửa sổ đầy đủ.');
    const w=minuteWindow(rows,now),key=JSON.stringify([w.origin,w.values]);
    if(cache?.key===key)return cache.value;
    if(busy)throw error('Đang chạy dự báo LSTM. Thử lại sau.',429);
    busy=true;
    try{const p=await predict(w.values);const value={model:p.model,metric:'temp',experimental:true,lookbackMinutes:180,inputPoints:INPUT_POINTS,issuedAt:new Date(now),dataEnd:new Date(w.origin),sampleCount:w.sampleCount,
      forecasts:p.values.map((value,i)=>({horizonMinutes:[15,30,60][i],targetAt:new Date(w.origin+[15,30,60][i]*60000),value})),
      warning:'LSTM 180 phút thử nghiệm; chưa đạt đầy đủ tiêu chí kiểm chứng và chưa được kiểm chứng sự cố ngoài ao thật. Không tự điều khiển thiết bị hoặc thay cảnh báo ngưỡng hiện tại.'};
      cache={key,value};return value;
    }finally{busy=false;}
  };
}
