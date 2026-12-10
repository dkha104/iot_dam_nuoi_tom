import {ICONS} from './icons.js';
import './lstm.js';
import './ph-lstm.js';
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
// Vẽ icon Lucide từ public/icons.js; cls dùng để ẩn/hiện icon theo giao diện sáng/tối.
const icon=(name,size=18,cls='')=>`<svg${cls?` class="${cls}"`:''} width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name]||ICONS.grid}</svg>`;
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(v,n=1)=>Number.isFinite(v)?new Intl.NumberFormat('vi-VN',{minimumFractionDigits:n,maximumFractionDigits:n}).format(v):'—';
const dt=(d,full=false)=>d?new Intl.DateTimeFormat('vi-VN',{...(full?{day:'2-digit',month:'2-digit'}:{}),hour:'2-digit',minute:'2-digit',timeZone:'Asia/Ho_Chi_Minh'}).format(new Date(d)):'—';
const ago=d=>!d?'chưa có dữ liệu':Date.now()-new Date(d)<60000?'vừa cập nhật':`${Math.max(1,Math.floor((Date.now()-new Date(d))/60000))} phút trước`;
const labels={temp:'Nhiệt độ nước',ph:'Độ pH',turb:'Độ đục',humidity:'Độ ẩm tại ao'};
const units={temp:'°C',ph:'pH',turb:'%',humidity:'%'};
const navs=[['overview','grid','Tổng quan'],['history','chart','Lịch sử dữ liệu'],['controls','sliders','Điều khiển'],['alerts','bell','Cảnh báo'],['weather','cloudSun','Thời tiết'],['camera','camera','Camera & an ninh'],['ai','brain','Phân tích & dự báo'],['settings','settings','Cài đặt']];
let S=null,page='overview',metric='temp',hours=24,historyPage=1,alertFilter='all',busy=false,renderId=0,lastRows=[],toastTimer,streaming=false,aiMetric='temp',pollFailures=0;
let camAiStatus=null,camAiResult=null,camAiBusy=false,installPrompt=null;
let chartSession='latest', chartSessions=[];
// Trạng thái riêng của giao diện v2 (không ảnh hưởng dữ liệu hay lệnh điều khiển).
let locked=false,sparkData={},sparkAt=0,shown={},enterNext=true,enterTimer,lastChartKey='',lenis=null;
const reduceMotion=()=>matchMedia('(prefers-reduced-motion: reduce)').matches;
const stamp=d=>new Intl.DateTimeFormat('vi-VN',{day:'2-digit',month:'2-digit',year:'numeric',hour:'2-digit',minute:'2-digit',second:'2-digit',hourCycle:'h23',timeZone:'Asia/Ho_Chi_Minh'}).format(new Date(d));
const nowRange=()=>({start:Date.now()-hours*3600000,end:Date.now()});
async function api(path,body){const r=await fetch(path,{...(body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-App-Token':S.token},body:JSON.stringify(body)})});let data;try{data=await r.json();}catch{throw Error('Máy chủ chưa sẵn sàng.');}if(r.status===401&&data.needPin){showLogin(S?'Phiên đăng nhập đã hết. Nhập lại mã PIN.':'');throw Error(data.error);}if(!r.ok)throw Error(data.error||(data.status==='unknown'?'Chưa rõ kết quả lệnh. Không tự gửi lại.':'Không thể hoàn tất thao tác.'));return data;}
function toast(text,error=false){const el=$('#toast');el.textContent=text;el.className=error?'error':'';el.style.display='block';clearTimeout(toastTimer);toastTimer=setTimeout(()=>el.style.display='none',6000);}
function observed(key){const telemetry=S.latest[key],rpc=S.rpcStates?.[key];return rpc&&(!telemetry||new Date(rpc.observedAt)>new Date(telemetry.observedAt))?rpc:telemetry;}
function fresh(key){if(pollFailures)return false;const p=observed(key);return p&&Date.now()-new Date(p.observedAt)<30000;}
function activeAlerts(){return S.alerts.filter(a=>a.active&&!a.acknowledgedAt);}
function pill(text,type=''){return `<span class="status-pill ${type}">${type==='critical'?icon('alert',10):'<i class="dot"></i>'}${esc(text)}</span>`;}
function metricState(key){const p=S.latest[key],t=S.settings.thresholds;if(!p)return ['Chưa có cảm biến','neutral'];if(!fresh(key))return ['Dữ liệu đã cũ','warning'];if(p.quality!=='valid')return ['Cần kiểm tra','warning'];const v=p.value;return key==='temp'&&(v<t.tempMin||v>t.tempMax)||key==='ph'&&(v<t.phMin||v>t.phMax)||key==='turb'&&v>t.turbMax?['Vượt ngưỡng','warning']:['Trong ngưỡng',''];}
function demoBanner(){return S.mode==='demo'?`<div class="demo-banner"><span>${icon('database',12)} <strong>KHÔNG GIAN MÔ PHỎNG</strong> · Dữ liệu cảm biến và thao tác điều khiển là minh họa, chưa kết nối mạch thật.</span><button class="banner-link" data-nav="settings">Cấu hình kết nối ${icon('arrow',10)}</button></div>`:'';}
function shell(){
 const today=new Intl.DateTimeFormat('vi-VN',{weekday:'long',day:'numeric',month:'long',year:'numeric',timeZone:'Asia/Ho_Chi_Minh'}).format(new Date());
 $('#app').innerHTML=`<div class="shell"><aside class="sidebar" data-lenis-prevent><div class="brand"><span class="brand-mark">${icon('shrimp',24)}</span><div><strong>AoTom Nexus</strong><small>GIÁM SÁT AO TÔM</small></div></div><div class="nav-caption">VẬN HÀNH & DỮ LIỆU</div><nav class="nav" aria-label="Điều hướng chính"><span class="nav-indicator" aria-hidden="true"></span>${navs.map(([id,i,l],n)=>`${n===7?'<div class="nav-sep"></div>':''}<button data-nav="${id}" class="${page===id?'active':''}">${icon(i,19)}<span>${l}</span>${id==='alerts'?'<span class="badge" id="alert-count">0</span>':''}</button>`).join('')}</nav><div class="side-bottom"><div class="device-note"><strong><i class="dot" id="side-dot"></i><span id="side-status">ESP32 DevKit V1</span></strong><p id="side-sync">Đang đồng bộ thiết bị</p></div><div class="side-footer"><div class="avatar">N4</div><div><strong>Nhóm 4 · BTL IoT</strong><small>${S.auth?.pin?'Đăng nhập bằng PIN':'Không gian cục bộ'}</small></div>${S.auth?.pin?`<button class="icon-btn logout-btn" data-action="logout" aria-label="Đăng xuất" title="Đăng xuất">${icon('lock',16)}</button>`:''}</div></div></aside><div class="scrim" aria-hidden="true"></div><div class="workspace"><header class="topbar"><div class="breadcrumbs"><button class="icon-btn mobile-menu" aria-label="Mở menu" id="menu">${icon('menu',18)}</button><span>Không gian làm việc</span>${icon('chevron',13)}<b id="breadcrumb">Tổng quan</b></div><div class="top-actions"><span class="top-date">${today}</span><button class="btn small install-btn" id="install-app" data-action="install-app" ${installPrompt?'':'hidden'}>${icon('download',14)} Cài app</button><span class="net-chip" id="net-chip" role="status" aria-live="polite"><i class="dot"></i><span class="net-text">Đang kết nối…</span></span><button class="icon-btn theme-btn" id="theme-toggle" aria-label="Đổi giao diện sáng / tối" title="Đổi giao diện sáng / tối">${icon('sun',18,'ic-sun')}${icon('moon',18,'ic-moon')}</button><button class="icon-btn" data-nav="alerts" aria-label="Xem cảnh báo">${icon('bell',18)}<i class="notify-dot" hidden></i></button></div></header><main class="content" id="main"></main><nav class="bottom-nav" aria-label="Điều hướng điện thoại"><button data-nav="overview">${icon('grid',21)}Tổng quan</button><button data-nav="controls">${icon('sliders',21)}Điều khiển</button><button data-nav="camera">${icon('camera',21)}Camera</button><button data-nav="alerts">${icon('bell',21)}Cảnh báo</button><button id="more-menu">${icon('menu',21)}Thêm</button></nav></div></div>`;
 chrome();render();
}
// Trạng thái kết nối hiển thị trên chip ở thanh trên cùng: ưu tiên lỗi nặng nhất.
function netState(){
 if(pollFailures)return ['bad','Mất kết nối máy chủ web'];
 if(S.mode==='live'&&!S.connection.connected)return ['bad','ThingsBoard mất kết nối'];
 if(!S.connection.deviceFresh)return ['warn','ESP32 chưa gửi dữ liệu mới'];
 return ['ok',S.mode==='demo'?'Trực tuyến · mô phỏng':'Trực tuyến'];
}
// Di chuyển thanh nền của menu tới mục đang chọn (hiệu ứng trượt).
function moveIndicator(){
 const ind=$('.nav-indicator'),a=$('.nav button.active');if(!ind)return;
 if(!a){ind.style.opacity='0';return;}
 ind.style.opacity='1';ind.style.height=a.offsetHeight+'px';ind.style.transform=`translateY(${a.offsetTop}px)`;
}
function chrome(){
 if(!S)return;$$('.laser-status').forEach(el=>{const t=document.createElement('div');t.innerHTML=laserStatus();morph(el,t.firstElementChild);});$('.notify-dot').hidden=activeAlerts().length===0;$('#alert-count').textContent=activeAlerts().length;$('#alert-count').toggleAttribute('data-zero',activeAlerts().length===0);$('#side-sync').textContent=S.mode==='demo'?'Chế độ mô phỏng · RAM':S.connection.connected?'ThingsBoard · '+ago(S.connection.lastSyncAt):'Chưa kết nối ThingsBoard';
 $('#side-dot').className='dot '+(S.connection.deviceFresh?'':'orange');
 $('#breadcrumb').textContent=navs.find(x=>x[0]===page)[2];$$('.nav button,.bottom-nav [data-nav]').forEach(el=>{el.classList.toggle('active',el.dataset.nav===page);el.setAttribute('aria-current',el.dataset.nav===page?'page':'false');});
 const chip=$('#net-chip');if(chip){const [cls,text]=netState();chip.className='net-chip '+cls;chip.querySelector('.net-text').textContent=text;chip.title=text;}
 moveIndicator();
}
function head(title,sub,actions=''){return `<div class="page-head"><div><div class="eyebrow">AOTOM NEXUS / ${esc(S.settings.pondName)}</div><h1>${title}</h1><p class="subtitle">${sub}</p></div><div class="head-actions">${actions}</div></div>${demoBanner()}${S.connection.error?`<div class="error-banner">${icon('alert',13)} ${esc(S.connection.error)}</div>`:''}`;}
const footer=()=>`<footer class="footer"><span>${icon('shrimp',14)} AoTom Nexus · Hệ thống an ninh & giám sát ao tôm · Nhóm 4</span><span><i class="dot"></i> ${S.mode==='demo'?'Mô phỏng cục bộ':'ThingsBoard → '+S.connection.database} · Giờ Việt Nam</span></footer>`;
function spark(color='#8da679'){return `<svg class="spark" viewBox="0 0 70 25" fill="none" aria-hidden="true"><path d="m0 20 6-3 6 1 6-7 6 3 6-8 6 5 6-3 6 2 6-7 6 1 8-2" stroke="${color}" stroke-width="1.4"/></svg>`;}
// Thang hiển thị cho thanh đo: rộng hơn vùng an toàn 50% mỗi bên và luôn chứa giá trị hiện tại.
function gaugeScale(key,lo,hi,val){
 if(key==='turb')return [0,100];
 const span=hi-lo;let a=lo-span*.5,b=hi+span*.5;
 if(Number.isFinite(val)){a=Math.min(a,val);b=Math.max(b,val);}
 if(key==='ph'){a=Math.max(0,a);b=Math.min(14,b);}
 return [a,b];
}
// Các điểm hợp lệ của 60 phút gần nhất (để vẽ đường xu hướng nhỏ trong thẻ).
function sparkRows(key){return (sparkData[key]||[]).filter(p=>p.quality==='valid'&&Number.isFinite(p.value));}
// Đường xu hướng 60 phút: dữ liệu thật từ /api/history, đứt đoạn khi gián đoạn > 5 phút.
function sparkSVG(key){
 if(!sparkData[key])return '<div class="s-empty">Đang tải xu hướng 60 phút…</div>';
 const rows=sparkRows(key);
 if(rows.length<2)return '<div class="s-empty">Chưa đủ dữ liệu trong 60 phút gần nhất</div>';
 const t0=Date.now()-3600000,t1=Date.now(),vals=rows.map(p=>p.value);
 let min=Math.min(...vals),max=Math.max(...vals);if(max-min<1e-9){min-=1;max+=1;}
 const X=t=>((new Date(t)-t0)/(t1-t0)*100).toFixed(2),Y=v=>(36-(v-min)/(max-min)*32).toFixed(2);
 const segs=[];let cur=[],prev=null;
 for(const p of rows){if(prev&&new Date(p.observedAt)-new Date(prev.observedAt)>300000){segs.push(cur);cur=[];}cur.push([X(p.observedAt),Y(p.value)]);prev=p;}
 segs.push(cur);
 const line=segs.map(s=>s.map(([x,y],i)=>(i?'L':'M')+x+','+y).join(' ')).join(' ');
 const area=segs.filter(s=>s.length>1).map(s=>`M${s[0][0]},40 `+s.map(([x,y])=>'L'+x+','+y).join(' ')+` L${s.at(-1)[0]},40 Z`).join(' ');
 return `<svg viewBox="0 0 100 40" preserveAspectRatio="none" role="img" aria-label="Xu hướng ${esc(labels[key])} trong 60 phút gần nhất, ${rows.length} điểm"><path class="s-area" d="${area}"/><path class="s-line" d="${line}"/></svg>`;
}
// So sánh giá trị hiện tại với số đo gần mốc 15 phút trước (± 3 phút). Không đủ dữ liệu thì không hiện.
function trendOf(key,val,d){
 if(!Number.isFinite(val))return '';
 const target=Date.now()-900000,near=sparkRows(key).filter(p=>Math.abs(new Date(p.observedAt)-target)<=180000);
 if(!near.length)return '';
 const ref=near.reduce((a,p)=>Math.abs(new Date(p.observedAt)-target)<Math.abs(new Date(a.observedAt)-target)?p:a),delta=val-ref.value;
 const eps={temp:.1,ph:.02,turb:1}[key]??0,dir=Math.abs(delta)<eps?'flat':delta>0?'up':'down';
 return `<span class="trend ${dir}" title="So với số đo khoảng 15 phút trước">${icon(dir,14)}${dir==='flat'?'Ổn định':(delta>0?'+':'−')+fmt(Math.abs(delta),d)}<span class="sr-only"> so với 15 phút trước</span></span>`;
}
function metricCard(key,ico,color=''){
 const p=S.latest[key],st=metricState(key),val=p?.quality==='valid'?p.value:null,d=key==='ph'?2:1;
 const [lo,hi]=waterBounds(key,S.settings.thresholds),g=gaugeScale(key,lo,hi,val);
 const pos=v=>Math.max(0,Math.min(100,(v-g[0])/(g[1]-g[0])*100));
 return `<article class="card metric-card ${color} ${st[1]==='warning'?'is-warn':''}" data-metric-card="${key}"><div class="metric-top"><span>${labels[key]}</span><span class="metric-icon">${icon(ico,20)}</span></div><div class="value-row"><div class="metric-value"><span class="num" data-count data-key="${key}" data-value="${val??''}" data-digits="${d}">${fmt(val,d)}</span><span class="unit">${units[key]}</span></div>${trendOf(key,val,d)}</div><div class="gauge ${val===null?'empty':''}" role="img" aria-label="${esc(labels[key])}: ${fmt(val,d)} ${units[key]}, ngưỡng ${fmt(lo,d)} đến ${fmt(hi,d)}"><span class="gauge-safe" style="left:${pos(lo).toFixed(2)}%;width:${(pos(hi)-pos(lo)).toFixed(2)}%"></span><span class="gauge-mark" style="left:${val===null?0:pos(val).toFixed(2)}%"></span></div><div class="metric-range"><span>${fmt(g[0],d)}</span><span>Ngưỡng ${fmt(lo,d)} – ${fmt(hi,d)} ${units[key]}</span><span>${fmt(g[1],d)}</span></div><div class="metric-spark">${sparkSVG(key)}</div><div class="metric-foot">${pill(...st)}<span>${p?ago(p.observedAt):'Chưa lắp cảm biến'}</span></div></article>`;
}
function chartCard(){return `<section class="card chart-card"><div class="card-head"><div><h2>Diễn biến chất lượng nước</h2><p class="card-desc">${S.mode==='demo'?'Dữ liệu mô phỏng':'Dữ liệu đo gốc'} · xem riêng từng đợt đo</p></div><span class="status-pill neutral">Giờ Việt Nam</span></div><div class="metric-tabs" role="group" aria-label="Chỉ số biểu đồ">${['temp','ph','turb'].map(k=>`<button class="${metric===k?'selected':''}" data-metric="${k}">${labels[k]}</button>`).join('')}</div><div class="session-controls" id="session-controls"><label class="session-picker" for="chart-session">Đợt đo<select id="chart-session" disabled><option>Đang tìm các đợt đo…</option></select></label><div class="session-buttons"><button class="icon-btn session-prev" data-session-step="-1" aria-label="Đợt đo trước" title="Đợt đo trước" disabled>${icon('chevron',14)}</button><button class="icon-btn" data-session-step="1" aria-label="Đợt đo sau" title="Đợt đo sau" disabled>${icon('chevron',14)}</button><button class="btn small" data-session-latest disabled>Đợt mới nhất</button></div></div><div class="session-range" id="session-range" aria-live="polite">Mỗi đợt được tách khi dữ liệu gián đoạn hơn 5 phút.</div><div class="chart-wrap" id="chart-area"><div class="skeleton" role="status">Đang tải biểu đồ…</div></div><div class="chart-footer"><i class="dot"></i><span id="chart-meta">Chỉ vẽ dữ liệu của đợt đang chọn.</span></div></section>`;}
function paintSessionControls(result){
 chartSessions=result.sessions;
 const list=chartSessions,select=$('#chart-session'),selected=chartSession==='latest'?list.at(-1):list.find(x=>x.id===chartSession);
 const selectedIndex=list.indexOf(selected);
 select.disabled=!list.length;
 select.innerHTML=list.length?list.slice().reverse().map((x,i)=>`<option value="${i===0?'latest':esc(x.id)}">${i===0?'Đợt gần nhất':'Đợt '+(list.length-i)} · ${stamp(x.startedAt)} → ${dt(x.endedAt)}</option>`).join(''):'<option value="latest">Chưa có đợt đo trong 7 ngày gần nhất</option>';
 if(chartSession!=='latest'&&!selected)select.insertAdjacentHTML('beforeend',`<option value="${esc(chartSession)}">Đợt đang chọn đã ngoài phạm vi tra cứu</option>`);
 select.value=chartSession;
 $('[data-session-step="-1"]').disabled=selectedIndex<=0;
 $('[data-session-step="1"]').disabled=selectedIndex<0||selectedIndex>=list.length-1;
 $('[data-session-latest]').disabled=!list.length||chartSession==='latest';
 const range=$('#session-range');
 range.classList.remove('session-stale');
 if(selected){
   const isLatest=selectedIndex===list.length-1;
   const stale=isLatest&&new Date(result.now)-new Date(selected.endedAt)>30000;
   range.classList.toggle('session-stale',stale);
   range.innerHTML=`<strong>${chartSession==='latest'?'Đợt gần nhất':'Đang xem đợt cũ'}</strong><span>${stamp(selected.startedAt)} → ${stamp(selected.endedAt)}</span><small>${stale?'Chưa nhận dữ liệu mới trong 30 giây gần nhất.':chartSession==='latest'?'Tự cập nhật khi có dữ liệu mới.':'Giữ nguyên đợt này khi dữ liệu mới được gửi lên.'}${result.truncated?' Phạm vi tra cứu đã chạm giới hạn 50.000 bản ghi.':''}</small>`;
 }else range.textContent=list.length?'Đợt đã ngoài phạm vi tra cứu. Bấm Đợt mới nhất để tiếp tục.':'Chưa có dữ liệu để tách đợt đo. Kiểm tra đồng bộ thiết bị.';
 return selected;
}

function controlRows(){return [['pump','pump','Bơm oxy','setPump'],['fan','fan','Quạt nước','setFan'],['auto','auto','Chế độ tự động','setAuto']].map(([key,i,label,method])=>{
 const p=observed(key),isFresh=fresh(key),on=p?.value===1,disabled=busy||pollFailures>0||!isFresh||S.mode==='live'&&!S.connection.connected;
 const state=!p?'Chưa có trạng thái':!isFresh?'Trạng thái đã cũ':on?'Đang bật':'Đang tắt',action=busy?'Đang gửi…':!isFresh?'Chưa rõ':on?'Tắt':'Bật';
 // Công tắc trượt: vị trí công tắc = trạng thái thật đọc từ telemetry / RPC, không đoán trước.
 return `<div class="control-row ${on&&isFresh?'is-on':''}" data-device="${key}"><div class="control-icon">${icon(i,20)}</div><div><strong>${label}</strong><small>${state}${p?.source==='rpc'?' · RPC':''}</small></div><button class="device-action ${on?'on':''} ${!isFresh?'unknown':''} ${busy?'busy':''}" role="switch" aria-checked="${on&&isFresh}" aria-label="${label}" title="${action}" data-command="${method}" data-value="${!on}" ${disabled?'disabled':''}><span class="switch-track"><span class="switch-thumb"></span></span><span class="sr-only">${action}</span></button>${commandFeedback(method)}</div>`;
}).join('');}
function controlCard(){return `<section class="card control-card"><div class="card-head"><div><h2>Điều khiển thiết bị</h2><p class="card-desc">${S.mode==='demo'?'Công tắc minh họa · không gửi lệnh thật':'Trạng thái từ telemetry / phản hồi RPC'}</p></div>${icon('sliders',18)}</div><div id="control-rows">${controlRows()}</div><div class="control-foot">${icon('auto',14)} Điều khiển bơm / quạt sẽ tắt Auto trên ESP32.</div></section>`;}
function pondScene(){return `<svg viewBox="0 0 420 200" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Sơ đồ minh họa ao nuôi, không phải ảnh camera"><rect width="420" height="200" fill="#d9e3cc"/><path d="M0 150 420 74v40L0 190z" fill="#cbd7b9"/><path d="M0 24 320 200h70L0 0z" fill="#b9c9a9"/><path d="m46 30 226 7 86 102-257 20z" fill="#b7c9a8"/><path d="m56 36 207 7 77 88-234 18z" fill="#9eb9a0"/><path d="m63 43 193 6 67 76-212 16z" fill="#afc8b5"/><path d="m74 69 195 8M85 94l202 4m-190 18 206 4" stroke="#c7dbcb" stroke-width="1" opacity=".6"/><path d="m267 30 92-5 48 57-91 15z" fill="#a8bd99"/><path d="m275 34 81-3 41 47-78 13z" fill="#b5ceb5"/><g fill="#92aa80"><circle cx="20" cy="56" r="16"/><circle cx="39" cy="173" r="20"/><circle cx="384" cy="153" r="24"/><circle cx="405" cy="122" r="15"/><circle cx="208" cy="184" r="10"/></g><path d="m170 98 15-5 8 7-15 5z" fill="#eef1d9"/><path d="m180 85 1 24m-12-11 23-1" stroke="#6b906e" stroke-width="2"/><path d="m293 146 33-3 20 19-34 5z" fill="#b2bca0"/><path d="m292 142 18-11 24 11-21 9z" fill="#8a9f7c"/></svg>`;}
function sampleWeather(){return {sample:true,fetchedAt:null,hours:Array.from({length:24},(_,i)=>({targetAt:new Date(Date.now()+i*3600000),airTemp:29+Math.sin(i/5)*3,humidity:78+i%8,rain:i>=4&&i<=6?18:0,rainProbability:i>=4&&i<=6?80:20,wind:12+i%5})),risks:[]};}
function weatherData(){return S.weather?{...S.weather,hours:S.weather.hours.filter(h=>new Date(h.targetAt).getTime()>=Date.now()-3600000)}:(S.mode==='demo'?sampleWeather():null);}

function waterBounds(key,t){return key==='temp'?[t.tempMin,t.tempMax]:key==='ph'?[t.phMin,t.phMax]:key==='turb'?[0,t.turbMax]:[null,null];}
function envelope(points){
 if(points.length<=500)return points;
 const size=Math.ceil(points.length/125),out=[];
 for(let i=0;i<points.length;i+=size){const b=points.slice(i,i+size);const picks=[b[0],b.reduce((a,p)=>p[1]<a[1]?p:a),b.reduce((a,p)=>p[1]>a[1]?p:a),b.at(-1)];out.push(...[...new Set(picks)].sort((a,b)=>a[0]-b[0]));}return out;
}
// Hàng chip trạng thái trong khối hero (giữ class .system-status để cập nhật trực tiếp).
function overviewStatus(){
 const tb=pollFailures?['bad','Mất kết nối web','wifiOff']:S.connection.connected?['ok','ThingsBoard · '+(S.mode==='demo'?'mô phỏng':'đã kết nối'),'wifi']:['bad','ThingsBoard · mất kết nối','wifiOff'];
 const esp=S.connection.deviceFresh&&!pollFailures?['ok','ESP32 · dữ liệu mới','activity']:['warn','ESP32 · dữ liệu cũ','activity'];
 const lp=S.latest.laser,known=fresh('laser')&&lp?.quality==='valid'&&[0,1].includes(lp.value);
 const laser=!known?['','Laser · chưa rõ trạng thái','radar']:lp.value===1?['bad pulse-chip','Laser · tia bị cắt','siren']:['ok','Laser · thông suốt','shield'];
 const last=['temp','ph','turb'].map(k=>S.latest[k]?.observedAt).filter(Boolean).sort().at(-1);
 return `<div class="system-status">${[tb,esp,laser,['','Lưu trữ: '+S.connection.database,'database']].map(([c,t,i])=>`<span class="chip ${c}">${icon(i,15)}${esc(t)}</span>`).join('')}<span class="updated">${icon('clock',13)} Số đo gần nhất: ${last?ago(last):'chưa có'}</span></div>`;
}
// Tiêu đề lớn tóm tắt tình trạng ao. Chỉ nói "ổn định" khi dữ liệu mới và cả 3 chỉ số trong ngưỡng.
function priorityAlerts(){
 const list=activeAlerts().slice().sort((a,b)=>(b.severity==='critical')-(a.severity==='critical'));
 const bad=['temp','ph','turb'].map(k=>[k,metricState(k)]).filter(([,s])=>s[1]!=='');
 let words,sub,cls;
 if(list.length){words=[[String(list.length)],['cảnh'],['báo'],['cần',1],['xử',1],['lý.',1]];sub=esc(list[0].title)+(list.length>1?` · và ${list.length-1} cảnh báo khác.`:'');cls=list.some(a=>a.severity==='critical')?'attention critical':'attention';}
 else if(!S.connection.deviceFresh){words=[['Đang'],['chờ'],['dữ',1],['liệu',1],['mới.',1]];sub='ESP32 chưa gửi số đo trong 30 giây gần nhất. Kiểm tra nguồn và Wi-Fi của mạch.';cls='attention';}
 else if(bad.length){words=[['Cần'],['kiểm',1],['tra',1],['chỉ',1],['số.',1]];sub=bad.map(([k,s])=>`${labels[k]}: ${s[0].toLowerCase()}`).join(' · ');cls='attention';}
 else{words=[['Ao'],['đang'],['ổn',1],['định.',1]];sub='Nhiệt độ, pH và độ đục đều nằm trong ngưỡng cài đặt trên web.';cls='';}
 return `<div class="priority-alert ${cls}"><h1 class="hero-title">${words.map(([w,a],i)=>`<span class="word${a?' accent':''}" style="--i:${i}">${w}</span>`).join(' ')}</h1><p>${sub}${list.length?` <button class="alert-link" data-nav="alerts">Xem cảnh báo ${icon('arrow',16)}</button>`:''}</p></div>`;
}
function laserStatus(){const p=S.latest.laser,known=fresh('laser')&&p?.quality==='valid'&&[0,1].includes(p.value);return '<span class="laser-status">'+pill(!known?'Laser · chưa rõ trạng thái':p.value===1?'Laser · tia bị cắt':'Laser · thông suốt',!known?'neutral':p.value===1?'critical':'')+'</span>';}
function cameraPreview(){const m=S.media[0];return m?`<img loading="lazy" src="/api/media/${encodeURIComponent(m._id)}" alt="Ảnh ao đã lưu"><span class="camera-label">Ảnh đã lưu · ${stamp(m.capturedAt)}</span>`:`<div class="empty-state">${icon('camera',32)}<strong>Chưa có ảnh đã lưu</strong><p>Mở camera để xem hoặc chụp ảnh.</p></div>`;}
function overview(){
 const w=weatherData(),h=w?.hours[0];
 return `<section class="hero"><div class="hero-glow" aria-hidden="true"></div><div class="hero-glow two" aria-hidden="true"></div><div class="hero-top"><span class="hero-pill"><span class="tag ${S.mode==='live'?'live':''}">${S.mode==='live'?'LIVE':'DEMO'}</span>${esc(S.settings.pondName)} · ESP32 DevKit V1</span><div class="hero-actions"><button class="btn" data-action="sync">${icon('refresh',16)} Đồng bộ ngay</button><button class="btn primary" data-nav="history">Xem lịch sử ${icon('arrow',16)}</button></div></div>${priorityAlerts()}${overviewStatus()}</section>${demoBanner()}${S.connection.error?`<div class="error-banner">${icon('alert',16)} ${esc(S.connection.error)}</div>`:''}<div class="section-label"><h2>${icon('droplets',20)} Chất lượng nước</h2><small>Cập nhật mỗi 5 giây · xu hướng 60 phút</small></div><div class="metric-grid water-metrics">${metricCard('temp','thermo')}${metricCard('ph','drop','blue')}${metricCard('turb','waves','amber')}</div><div class="main-grid">${chartCard()}${controlCard()}</div><div class="bottom-grid operations-bottom"><section class="card lift reveal"><div class="card-head"><div><h2>Camera & an ninh</h2><p class="card-desc">ESP32-CAM · ${S.connection.camera?'đã cấu hình':'chưa kết nối'}</p></div><button class="btn link" data-nav="camera">Mở camera ${icon('arrow',16)}</button></div><div class="camera-thumb">${cameraPreview()}</div><div class="camera-bottom">${laserStatus()}<span>Không phải ảnh trực tiếp</span></div></section><section class="card lift reveal"><div class="card-head"><div><h2>Thời tiết tại ao</h2><p class="card-desc">${h?(w.sample?'Dữ liệu minh họa':'Open-Meteo · lấy '+stamp(w.fetchedAt)):'Chưa có dự báo'}</p></div><button class="btn link" data-nav="weather">Chi tiết ${icon('arrow',16)}</button></div>${h?`<div class="weather-now"><span class="w-icon">${icon(h.rain>0?'rain':'cloudSun',30)}</span><div class="weather-temp">${fmt(h.airTemp)}<small> °C không khí</small></div></div><div class="weather-meta"><span>Mưa<b>${fmt(h.rain)} mm/h</b></span><span>Gió<b>${fmt(h.wind,0)} km/h</b></span><span>Độ ẩm KK<b>${fmt(h.humidity,0)}%</b></span></div>`:`<div class="panel"><p>Chưa có dự báo cho vị trí này.</p><button class="btn" data-nav="weather">Xem thời tiết</button></div>`}</section></div>`+footer();
}
function commandFeedback(method){const c=S.commands.find(c=>c.method===method);if(!c)return '';const names={pending:'Đang chờ phản hồi',acknowledged:'ESP32 đã phản hồi',unknown:'Chưa rõ kết quả · không tự gửi lại',rejected:'Phản hồi khác yêu cầu',failed:'Gửi lệnh thất bại'};return `<p class="command-feedback ${['unknown','failed','rejected'].includes(c.status)?'warning':''}">${esc(names[c.status]||c.status)} · ${dt(c.completedAt||c.createdAt,true)}</p>`;}
function syncURL(replace=false){const q=new URLSearchParams({page,metric,hours:String(hours),session:chartSession,filter:alertFilter});const url='#'+q.toString();if(location.hash!==url)window.history[replace?'replaceState':'pushState'](null,'',url);}
function readURL(){const q=new URLSearchParams(location.hash.slice(1));page=navs.some(n=>n[0]===q.get('page'))?q.get('page'):'overview';metric=Object.hasOwn(labels,q.get('metric'))?q.get('metric'):'temp';hours=[6,24,168,720].includes(+q.get('hours'))?+q.get('hours'):24;chartSession=q.get('session')||'latest';alertFilter=['all','active','acked'].includes(q.get('filter'))?q.get('filter'):'all';}
function morph(old,fresh){
 if(old.nodeType!==fresh.nodeType||old.nodeName!==fresh.nodeName){old.replaceWith(fresh.cloneNode(true));return;}
 if(old.nodeType===3){if(old.nodeValue!==fresh.nodeValue)old.nodeValue=fresh.nodeValue;return;}
 if(old.nodeType!==1)return;
 if(old===document.activeElement && ['SELECT','INPUT','TEXTAREA'].includes(old.tagName))return;
 for(const a of [...old.attributes])if(!fresh.hasAttribute(a.name))old.removeAttribute(a.name);
 for(const a of [...fresh.attributes])if(old.getAttribute(a.name)!==a.value)old.setAttribute(a.name,a.value);
 for(let i=0;i<fresh.childNodes.length;i++){if(old.childNodes[i])morph(old.childNodes[i],fresh.childNodes[i]);else old.append(fresh.childNodes[i].cloneNode(true));}
 while(old.childNodes.length>fresh.childNodes.length)old.lastChild.remove();
}
// Số chạy dần tới giá trị mới (lần đầu chạy từ 0). Giá trị cuối luôn là số đo thật.
function animateNumbers(){
 for(const el of $$('[data-count]')){
  const key=el.dataset.key,to=parseFloat(el.dataset.value),d=+el.dataset.digits,from=shown[key];
  if(!Number.isFinite(to)){delete shown[key];continue;}
  shown[key]=to;
  const a=Number.isFinite(from)?from:0;if(a===to||reduceMotion())continue;
  const t0=performance.now(),dur=Number.isFinite(from)?650:1200,target=el.dataset.value;
  const step=now=>{if(!el.isConnected||el.dataset.value!==target)return;const k=Math.min(1,(now-t0)/dur),e=1-Math.pow(1-k,4);el.textContent=fmt(a+(to-a)*e,d);if(k<1)requestAnimationFrame(step);};
  requestAnimationFrame(step);
 }
}
// Lấy dữ liệu 60 phút cho đường xu hướng; tối đa 1 lần / 30 giây (trừ khi force).
async function loadSpark(force=false){
 if(!force&&Date.now()-sparkAt<30000)return false;
 sparkAt=Date.now();const end=Date.now(),start=end-3600000,keys=['temp','ph','turb'];
 try{const res=await Promise.all(keys.map(k=>api(`/api/history?metric=${k}&start=${start}&end=${end}&limit=5000`)));keys.forEach((k,i)=>sparkData[k]=res[i].rows);return true;}catch{return false;}
}
function patchMetrics(){const t=document.createElement('div');t.innerHTML=overview();const a=$('.water-metrics'),b=t.querySelector('.water-metrics');if(a&&b)morph(a,b);animateNumbers();}
async function updateLive(){
 if(page==='overview'){
  await loadSpark();
  const t=document.createElement('div');t.innerHTML=overview();
  for(const selector of ['.system-status','.priority-alert','.water-metrics','#control-rows','.operations-bottom']){const a=$(selector),b=t.querySelector(selector);if(a&&b)morph(a,b);}
  animateNumbers();
  if(!document.activeElement?.closest('.chart-card')&&!$('.chart-card:hover'))await loadChart(renderId);
 }else if(page==='controls'){const t=$('#main').cloneNode(false);t.innerHTML=controlsView();morph($('#main'),t);}
 else if(page==='alerts'&&!document.activeElement?.closest('.alert-list')){const t=$('#main').cloneNode(false);t.innerHTML=alertsView();morph($('#main'),t);}
}

function legacyOverview(){
 const active=activeAlerts(),event=active[0]||S.alerts[0],w=weatherData(),hour=w?.hours[0];
 return head('Tổng quan ao nuôi','Theo dõi môi trường, thiết bị và an ninh trong cùng một không gian.',`<button class="btn" data-action="sync">${icon('refresh',13)} Đồng bộ</button><button class="btn primary" data-nav="history">${icon('download',13)} Xuất dữ liệu</button>`)+
 `<div class="overview-strip"><span class="pond-select">${icon('drop',14)} ${esc(S.settings.pondName)}</span><span class="strip-sep"></span><i class="dot ${S.connection.deviceFresh?'':'orange'}"></i><span>${S.mode==='demo'?'ESP32 · mô phỏng':S.connection.deviceFresh&&!pollFailures?'ESP32 · dữ liệu mới':'ESP32 · chưa có dữ liệu mới'}</span><span class="right">${icon('clock',11)} Cập nhật mỗi 5 giây</span></div><div class="metric-grid">${metricCard('temp','thermo')}${metricCard('ph','drop','blue')}${metricCard('turb','waves','amber')}<article class="card metric-card"><div class="metric-top"><span>An ninh ao nuôi</span><span class="metric-icon">${icon('shield',16)}</span></div><div class="metric-value" style="font-size:25px;line-height:1.85">${!fresh('laser')?'Chưa rõ':S.latest.laser?.value?'Xâm nhập':'An toàn'}</div><div class="metric-foot">${pill(!fresh('laser')?'Chưa có dữ liệu mới':S.latest.laser?.value?'Tia bị cắt':'Laser thông suốt',!fresh('laser')?'neutral':S.latest.laser?.value?'critical':'')}<span>Hàng rào laser</span></div></article></div><div class="main-grid">${chartCard()}${controlCard()}</div><div class="bottom-grid"><section class="card"><div class="card-head"><h2>Cảnh báo gần đây</h2><button class="btn link" data-nav="alerts">Xem tất cả ${icon('arrow',12)}</button></div><div class="event-body">${event?`<div class="event-item"><span class="event-symbol">${icon(event.active?'alert':'check',15)}</span><div><strong>${esc(event.title)}</strong><p>${esc(event.detail).slice(0,135)}</p><div class="event-time">${dt(event.createdAt,true)} · ${event.source==='demo'?'Minh họa':event.active?'Đang diễn ra':'Đã kết thúc'}</div></div></div>`:'<div class="empty-small">Chưa ghi nhận cảnh báo.</div>'}</div></section><section class="card"><div class="card-head"><h2>Thời tiết tại ao</h2><button class="btn link" data-nav="weather">Chi tiết ${icon('arrow',12)}</button></div>${hour?`<div class="weather-mini"><span class="weather-icon">${icon('cloud',40)}</span><div><div class="weather-temp">${fmt(hour.airTemp)}<small> °C</small></div><p>${w.sample?'Kịch bản thời tiết minh họa':'Dự báo không khí · '+dt(hour.targetAt)+' · <a href="https://open-meteo.com/" target="_blank" rel="noopener noreferrer">Open-Meteo</a>'}</p></div></div><div class="weather-mini-meta"><span>Độ ẩm ${fmt(hour.humidity,0)}%</span><span>Mưa ${fmt(hour.rain)} mm/h</span><span>Gió ${fmt(hour.wind,0)} km/h</span></div>`:'<div class="event-body empty-small">Cấu hình tọa độ để lấy dự báo thời tiết.</div>'}</section><section class="card"><div class="card-head"><h2>Camera ao nuôi</h2><button class="btn link" data-nav="camera">Mở camera ${icon('arrow',12)}</button></div><div class="camera-thumb">${pondScene()}<span class="camera-label">SƠ ĐỒ MINH HỌA · KHÔNG PHẢI ẢNH TRỰC TIẾP</span></div><div class="camera-bottom"><span>ESP32-CAM / ${S.connection.camera?'Đã cấu hình':'Chưa kết nối'}</span><span>${icon('camera',11)}</span></div></section></div>`+footer();
}
// Trang Lịch sử: bộ lọc + thống kê + biểu đồ cả khoảng thời gian + bảng bản ghi gốc.
function historyView(){return head('Lịch sử dữ liệu','Tra cứu dữ liệu đo gốc, kiểm tra chất lượng và xuất tập dữ liệu CSV.',`<button class="btn primary" data-action="export">${icon('download',16)} Tải CSV</button>`)+`<section class="card history-card"><div class="toolbar"><label class="field">Chỉ số<select id="history-metric">${Object.entries(labels).map(([k,l])=>`<option value="${k}" ${metric===k?'selected':''}>${l}</option>`).join('')}</select></label><label class="field">Khoảng thời gian<select id="history-hours">${[[6,'6 giờ'],[24,'24 giờ'],[168,'7 ngày'],[720,'30 ngày']].map(([h,l])=>`<option value="${h}" ${hours===h?'selected':''}>${l}</option>`).join('')}</select></label><div class="range-chip" id="history-range">${icon('clock',15)} ${stamp(nowRange().start)} → ${stamp(nowRange().end)}</div></div><div class="history-stats" id="history-stats">${['Số bản ghi','Thấp nhất','Cao nhất','Trung bình','Ngoài ngưỡng'].map(l=>`<div class="hstat"><small>${l}</small><b class="skeleton-text">&nbsp;</b></div>`).join('')}</div><div class="chart-wrap" id="chart-area"><div class="skeleton" role="status">Đang tải biểu đồ…</div></div><div class="chart-footer"><i class="dot"></i><span id="chart-meta">Biểu đồ dùng cùng dữ liệu với bảng bên dưới.</span></div><div class="notice history-notice">${icon('database',16)}<span>Giữ nguyên thời điểm gốc từ ThingsBoard. Giá trị thiếu lưu <code>null</code>, không thay bằng 0. Dữ liệu độ đục hiện là %, chưa phải NTU.</span></div></section><section class="card"><div class="card-head"><div><h2>Bản ghi đo gốc</h2><p class="card-desc">Mới nhất ở trên · 20 bản ghi mỗi trang</p></div>${icon('history',18)}</div><div id="history-table"><div class="empty-state">Đang tải dữ liệu…</div></div></section>`+footer();}
const commandLabels={setPump:'Bơm oxy',setFan:'Quạt nước',setAuto:'Auto'};
const commandIcons={setPump:'pump',setFan:'fan',setAuto:'auto'};
const commandStatus={pending:['Đang chờ','warning'],acknowledged:['Đã phản hồi',''],unknown:['Chưa xác định','warning'],failed:['Thất bại','critical'],rejected:['Không khớp','critical']};
function commandTable(){return S.commands.length?`<div class="table-wrap"><table><thead><tr><th>THỜI GIAN</th><th>THIẾT BỊ</th><th>YÊU CẦU</th><th>TRẠNG THÁI</th><th>NGUỒN</th></tr></thead><tbody>${S.commands.map(c=>`<tr><td>${dt(c.createdAt,true)}</td><td><span class="cell-device">${icon(commandIcons[c.method]||'sliders',16)}${commandLabels[c.method]}</span></td><td><span class="req ${c.requestedValue?'on':''}">${c.requestedValue?'Bật':'Tắt'}</span></td><td title="${esc(c.error||'')}">${pill(...(commandStatus[c.status]||[c.status,'neutral']))}</td><td>${c.source==='demo'?'Mô phỏng':'ThingsBoard RPC'}</td></tr>`).join('')}</tbody></table></div>`:`<div class="empty-state">${icon('sliders',28)}<strong>Chưa có lệnh điều khiển</strong><p>Lịch sử sẽ ghi lại yêu cầu và phản hồi từ thiết bị.</p></div>`;}
// Ba ô thiết bị lớn của trang Điều khiển. GPIO lấy theo bảng chân trong tài liệu dự án.
const devices=[['pump','pump','Bơm oxy','setPump','Relay GPIO 26 · kích mức thấp'],['fan','fan','Quạt nước','setFan','Relay GPIO 33 · kích mức thấp'],['auto','auto','Chế độ tự động','setAuto','ESP32 tự bật bơm + quạt khi nhiệt độ hoặc độ đục vượt ngưỡng']];
function deviceTiles(){return devices.map(([key,i,label,method,desc])=>{
 const p=observed(key),isFresh=fresh(key),on=p?.value===1,disabled=busy||pollFailures>0||!isFresh||S.mode==='live'&&!S.connection.connected;
 const state=!p?'Chưa có trạng thái':!isFresh?'Trạng thái đã cũ':on?'Đang bật':'Đang tắt',action=busy?'Đang gửi…':!isFresh?'Chưa rõ':on?'Tắt':'Bật';
 return `<article class="card device-tile ${on&&isFresh?'is-on':''} ${!isFresh?'is-stale':''}" data-device="${key}"><div class="tile-top"><span class="tile-icon control-icon">${icon(i,28)}</span><button class="device-action ${on?'on':''} ${!isFresh?'unknown':''} ${busy?'busy':''}" role="switch" aria-checked="${on&&isFresh}" aria-label="${label}" title="${action}" data-command="${method}" data-value="${!on}" ${disabled?'disabled':''}><span class="switch-track"><span class="switch-thumb"></span></span><span class="sr-only">${action}</span></button></div><h3>${label}</h3><p class="tile-state"><i class="dot ${on&&isFresh?'':isFresh?'off':'orange'}"></i>${state}${p?.source==='rpc'?' · RPC':''}${p?' · '+ago(p.observedAt):''}</p><p class="tile-desc">${desc}</p>${commandFeedback(method)}</article>`;
}).join('');}
function controlsView(){
 const autoOn=fresh('auto')&&observed('auto')?.value===1;
 const flow=[['grid','Web','Gửi yêu cầu đến backend trên máy tính.'],['database','Backend','Gọi RPC hai chiều của ThingsBoard.'],['wifi','ThingsBoard','Chuyển lệnh qua MQTT tới ESP32.'],['activity','ESP32','Đóng/ngắt relay, trả về trạng thái để web đọc lại.']];
 return head('Điều khiển thiết bị','Giám sát trạng thái và gửi lệnh đến bộ điều khiển ESP32.')+`<div class="notice ${autoOn?'amber':''} auto-note">${icon('auto',16)}<span>${autoOn?'<strong>Auto đang bật.</strong> Bật / tắt bơm hoặc quạt bằng tay sẽ tắt Auto trên ESP32.':'Auto đang tắt hoặc chưa rõ. Bơm và quạt chỉ đổi khi bạn gửi lệnh.'}</span></div><div class="device-grid" id="control-rows">${deviceTiles()}</div><section class="card panel flow-card"><div class="subhead"><div><h2>Lệnh đi qua những đâu?</h2><p class="card-desc">Bơm, quạt dùng <code>setPump</code>, <code>setFan</code>; tự động dùng <code>setAuto</code>.</p></div>${icon('link',18)}</div><ol class="flow">${flow.map(([i,t,d],n)=>`<li><span class="flow-icon">${icon(i,20)}</span><span class="flow-num">0${n+1}</span><strong>${t}</strong><p>${d}</p></li>`).join('')}</ol><div class="notice amber">${icon('alert',16)} Hết thời gian chờ nghĩa là chưa xác định kết quả, web không tự gửi lại lệnh. Phản hồi RPC xác nhận ESP32 đã xử lý lệnh, chưa chứng minh motor đã quay.</div></section><section class="card"><div class="card-head"><div><h2>Nhật ký điều khiển</h2><p class="card-desc">30 lệnh gần nhất</p></div>${icon('history',18)}</div>${commandTable()}</section>`+footer();
}
// ---------- Trang Cảnh báo ----------
const alertKind={security:['siren','An ninh'],threshold:['gauge','Vượt ngưỡng'],sensor:['activity','Cảm biến'],connection:['wifiOff','Kết nối'],weather:['rain','Thời tiết']};
// Nhãn ngày theo giờ Việt Nam để nhóm cảnh báo: Hôm nay / Hôm qua / dd/mm/yyyy.
function dayLabel(d){const f=x=>new Intl.DateTimeFormat('vi-VN',{day:'2-digit',month:'2-digit',year:'numeric',timeZone:'Asia/Ho_Chi_Minh'}).format(new Date(x)),k=f(d);return k===f(Date.now())?'Hôm nay':k===f(Date.now()-86400000)?'Hôm qua':k;}
function alertsView(){
 const all=S.alerts,active=all.filter(a=>a.active),crit=active.filter(a=>a.severity==='critical'),unseen=all.filter(a=>!a.acknowledgedAt);
 const list=all.slice().sort((a,b)=>(b.active-a.active)||((b.severity==='critical')-(a.severity==='critical'))||(new Date(b.createdAt)-new Date(a.createdAt))).filter(a=>alertFilter==='all'||alertFilter==='active'&&a.active||alertFilter==='acked'&&a.acknowledgedAt);
 const stats=[['Đang diễn ra',active.length,'bell',active.length?'warn':''],['Nghiêm trọng',crit.length,'siren',crit.length?'bad':''],['Chưa xem',unseen.length,'eye',''],['Trong danh sách',all.length,'history','']];
 let lastDay='';
 const items=list.map((a,i)=>{const [ic,kind]=alertKind[a.kind]||['alert','Khác'],day=a.active?'Đang diễn ra':dayLabel(a.createdAt),sep=day!==lastDay?`<li class="day-sep"><span>${day}</span></li>`:'';lastDay=day;
  return `${sep}<li class="alert-item ${a.active?'is-active':''} ${a.severity==='critical'?'is-critical':''}" style="--d:${Math.min(i,8)*40}ms"><span class="event-symbol">${icon(ic,19)}</span><div class="alert-content"><div class="alert-title-row"><h3>${esc(a.title)}</h3>${pill(a.severity==='critical'?'Nghiêm trọng':'Lưu ý',a.severity==='critical'?'critical':'warning')}</div><p>${esc(a.detail)}</p><div class="alert-meta"><span>${icon('clock',13)} ${dt(a.createdAt,true)}</span><span>${icon('link',13)} ${esc(a.source||kind)}</span><span class="kind-tag">${kind}</span><span>${a.active?'<i class="dot red live-dot"></i> Đang diễn ra':'Đã kết thúc / thông tin dự báo'}${a.resolvedAt?' · kết thúc '+dt(a.resolvedAt):''}</span></div></div><div class="alert-actions">${a.acknowledgedAt?`<span class="seen">${icon('circleCheck',15)} Đã xác nhận</span>`:`<button class="btn small" data-ack="${esc(a._id)}">${icon('check',14)} Đánh dấu đã xem</button>`}</div></li>`;}).join('');
 return head('Trung tâm cảnh báo','Theo dõi vượt ngưỡng, tình trạng cảm biến và sự kiện an ninh.')+`<div class="stat-strip">${stats.map(([l,v,i,c])=>`<div class="card stat-tile ${c}"><span class="stat-icon">${icon(i,18)}</span><small>${l}</small><b>${v}</b></div>`).join('')}</div><section class="card alerts-card"><div class="filters" role="tablist" aria-label="Lọc cảnh báo">${[['all','Tất cả',all.length],['active','Đang diễn ra',active.length],['acked','Đã xác nhận',all.filter(a=>a.acknowledgedAt).length]].map(([k,l,n])=>`<button class="filter ${alertFilter===k?'active':''}" data-filter="${k}" role="tab" aria-selected="${alertFilter===k}">${l}<span class="count">${n}</span></button>`).join('')}</div>${list.length?`<ol class="alert-list">${items}</ol>`:`<div class="empty-state">${icon('shield',30)}<strong>Không có cảnh báo trong bộ lọc này</strong><p>Cảnh báo mới sẽ xuất hiện khi nhận được dữ liệu phù hợp điều kiện.</p></div>`}</section><div class="notice">${icon('alert',16)}<span>Xác nhận đã xem không xóa cảnh báo và không tắt còi / relay trên ESP32. Cảnh báo web chưa gửi thêm tin Zalo; Rule Chain hiện tại tiếp tục đảm nhiệm luồng đó.</span></div>`+footer();
}
// ---------- Trang Thời tiết ----------
// Biểu đồ 24 giờ: đường nhiệt độ không khí + cột lượng mưa (chỉ dùng số liệu trong w.hours).
function weatherChart(hours){
 const W=760,H=200,n=hours.length;if(n<2)return '';
 const temps=hours.map(h=>h.airTemp).filter(Number.isFinite),rains=hours.map(h=>Number.isFinite(h.rain)?h.rain:0);
 if(!temps.length)return '';
 let tmin=Math.min(...temps),tmax=Math.max(...temps);if(tmax-tmin<2){tmin-=1;tmax+=1;}
 const rmax=Math.max(5,...rains),x=i=>40+i*(W-60)/(n-1),yt=v=>24+(1-(v-tmin)/(tmax-tmin))*110,bw=Math.max(4,(W-60)/n*.5);
 const pts=hours.map((h,i)=>Number.isFinite(h.airTemp)?[x(i),yt(h.airTemp)]:null),segs=[];let cur=[];
 for(const p of pts){if(p)cur.push(p);else{if(cur.length)segs.push(cur);cur=[];}}if(cur.length)segs.push(cur);
 const bars=hours.map((h,i)=>{const r=Number.isFinite(h.rain)?h.rain:0,bh=r/rmax*44;return `<rect class="w-bar" x="${(x(i)-bw/2).toFixed(1)}" y="${(186-bh).toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(bh,1).toFixed(1)}" rx="2"><title>${esc(dt(h.targetAt))}: mưa ${fmt(h.rain)} mm/h</title></rect>`;}).join('');
 const labels=hours.map((h,i)=>i%3===0?`<text x="${x(i).toFixed(1)}" y="${H-0}" text-anchor="middle">${new Intl.DateTimeFormat('vi-VN',{hour:'2-digit',minute:'2-digit',hourCycle:'h23',timeZone:'Asia/Ho_Chi_Minh'}).format(new Date(h.targetAt))}</text>`:'').join('');
 const dots=hours.map((h,i)=>Number.isFinite(h.airTemp)&&i%3===0?`<circle class="w-dot" cx="${x(i).toFixed(1)}" cy="${yt(h.airTemp).toFixed(1)}" r="3.5"><title>${esc(dt(h.targetAt))}: ${fmt(h.airTemp)} °C</title></circle><text class="w-val" x="${x(i).toFixed(1)}" y="${(yt(h.airTemp)-10).toFixed(1)}" text-anchor="middle">${fmt(h.airTemp,0)}°</text>`:'').join('');
 return `<svg class="weather-chart" viewBox="0 0 ${W} ${H+6}" role="img" aria-label="Nhiệt độ không khí và lượng mưa 24 giờ tới"><defs><linearGradient id="w-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" style="stop-color:var(--amber);stop-opacity:.22"/><stop offset="100%" style="stop-color:var(--amber);stop-opacity:0"/></linearGradient></defs><path class="grid" d="M40 186H${W-20}"/>${bars}${segs.filter(s=>s.length>1).map(s=>`<path class="w-area" d="${smoothPath(s)} L${s.at(-1)[0].toFixed(1)},150 L${s[0][0].toFixed(1)},150 Z"/><path class="w-line" pathLength="1" d="${smoothPath(s)}"/>`).join('')}${dots}${labels}</svg>`;
}
// Giờ đầu tiên trong dự báo vượt một ngưỡng (để báo "sắp vượt lúc ..."). Không có thì trả null.
function firstOver(hours,key,limit){return hours.find(h=>Number.isFinite(h[key])&&h[key]>=limit)||null;}
function weatherView(){
 const w=weatherData(),s=S.settings,coords=s.latitude===null?'Chưa cấu hình vị trí':`${s.latitude}, ${s.longitude}`,h=w?.hours[0],old=w&&!w.sample&&Date.now()-new Date(w.fetchedAt)>10800000;
 const rules=[['rain','Mưa lớn','rain',s.weather.rainMm,'mm/giờ'],['wind','Gió mạnh','wind',s.weather.windKmh,'km/h'],['airTemp','Nắng nóng','sun',s.weather.hotC,'°C']].map(([k,l,i,lim,u])=>{const hit=w?firstOver(w.hours,k,lim):null;return `<div class="rule ${hit?'hit':''}"><span class="rule-icon">${icon(i,20)}</span><div><strong>${l}</strong><small>Từ ${lim} ${u}</small></div><span class="rule-state">${!w?'Chưa có dự báo':hit?`Từ ${new Intl.DateTimeFormat('vi-VN',{hour:'2-digit',minute:'2-digit',hourCycle:'h23',timeZone:'Asia/Ho_Chi_Minh'}).format(new Date(hit.targetAt))}`:'Không vượt trong 24 giờ'}</span></div>`;}).join('');
 return head('Thời tiết & cảnh báo sớm','Đưa dự báo khí tượng vào việc theo dõi môi trường ao.',`<button class="btn" data-nav="settings">${icon('settings',15)} Vị trí ao</button><button class="btn primary" data-action="weather">${icon('refresh',15)} Lấy dự báo thật</button>`)+(w?.sample?`<div class="notice amber">${icon('alert',16)}<span>Số liệu bên dưới là <strong>kịch bản minh họa</strong>. Nhập tọa độ trong Cài đặt và bấm Lấy dự báo thật để dùng API Open-Meteo.</span></div>`:'')+`<div class="weather-top">${h?`<section class="card weather-hero lift"><div class="hero-glow" aria-hidden="true"></div><div class="wh-top"><span class="hero-pill"><span class="tag">${w.sample?'MINH HỌA':'OPEN-METEO'}</span>${esc(coords)}</span>${pill(w.sample?'Minh họa':old?'Dự báo đã cũ':'Mới cập nhật',w.sample||old?'warning':'')}</div><div class="wh-main"><span class="wh-icon">${icon(h.rain>0?'rain':'cloudSun',56)}</span><div><div class="wh-temp">${fmt(h.airTemp)}<span>°C</span></div><p>Không khí · giờ hiện tại${w.fetchedAt?' · lấy lúc '+dt(w.fetchedAt,true):''}</p></div></div><div class="weather-meta">${[['Mưa',fmt(h.rain)+' mm/h','rain'],['Xác suất mưa',fmt(h.rainProbability,0)+'%','droplets'],['Gió',fmt(h.wind,0)+' km/h','wind'],['Độ ẩm KK',fmt(h.humidity,0)+'%','drop']].map(([l,v,i])=>`<span>${icon(i,15)}${l}<b>${v}</b></span>`).join('')}</div></section>`:`<section class="card panel"><div class="empty-state">${icon('cloud',32)}<strong>Chưa có dữ liệu thời tiết</strong><p>Cần tọa độ ao trong Cài đặt và kết nối Internet.</p></div></section>`}<section class="card panel rules-card"><div class="subhead"><div><h2>Quy tắc cảnh báo sớm</h2><p class="card-desc">So với dự báo 24 giờ tới</p></div>${icon('bell',18)}</div><div class="rules">${rules}</div><div class="notice">${icon('alert',15)}<span>Ngưỡng phục vụ đồ án, cần hiệu chỉnh theo ao thực tế. Thời tiết là dữ liệu bên ngoài, không thay thế cảm biến nước.</span></div></section></div>${w?`<section class="card panel"><div class="subhead"><div><h2>24 giờ tới</h2><p class="card-desc"><i class="lg lg-line"></i>Nhiệt độ không khí <i class="lg lg-bar"></i>Lượng mưa mm/h</p></div>${icon('chart',18)}</div><div class="weather-chart-wrap">${weatherChart(w.hours)}</div><div class="hour-strip" data-lenis-prevent>${w.hours.map(x=>`<div class="hour-chip ${x.rain>0?'rainy':''}"><small>${new Intl.DateTimeFormat('vi-VN',{hour:'2-digit',minute:'2-digit',hourCycle:'h23',timeZone:'Asia/Ho_Chi_Minh'}).format(new Date(x.targetAt))}</small>${icon(x.rain>0?'rain':'sun',22)}<b>${fmt(x.airTemp,0)}°</b><span class="prob"><i style="width:${Math.max(0,Math.min(100,x.rainProbability||0))}%"></i></span><small>${fmt(x.rainProbability,0)}%</small></div>`).join('')}</div></section><details class="card panel weather-table"><summary>Bảng chi tiết theo giờ <span class="card-desc">${w.sample?'Dữ liệu minh họa':'Nguồn: <a href="https://open-meteo.com/" target="_blank" rel="noopener noreferrer">Open-Meteo</a> · CC BY 4.0'}</span></summary><div class="table-wrap"><table><thead><tr><th>GIỜ VIỆT NAM</th><th>KHÔNG KHÍ</th><th>ĐỘ ẨM</th><th>MƯA / GIỜ</th><th>XÁC SUẤT MƯA</th><th>GIÓ</th></tr></thead><tbody>${w.hours.map(h=>`<tr><td>${dt(h.targetAt,true)}</td><td>${fmt(h.airTemp)} °C</td><td>${fmt(h.humidity,0)}%</td><td>${fmt(h.rain)} mm</td><td>${fmt(h.rainProbability,0)}%</td><td>${fmt(h.wind,0)} km/h</td></tr>`).join('')}</tbody></table></div></details>`:''}`+footer();
}
// ---------- Trang Camera & an ninh ----------
function camAiPanelBody(){
 const st=camAiStatus,res=camAiResult;
 const badge=!st?pill('Đang kiểm tra…','neutral'):st.available?pill(`Sẵn sàng · ${st.detector}`,''):pill('Dịch vụ AI chưa chạy','warning');
 const recent=st?.recentDetections||[];
 return `<div class="subhead"><div><h2>AI nhận diện người</h2><p class="card-desc">Hỗ trợ song song: tải ảnh demo để kiểm tra ngay hoặc phân tích ảnh chụp từ ESP32-CAM.</p></div>${badge}</div>`+
  (st&&!st.available?`<div class="notice amber">${icon('alert',15)}<span>${esc(st.error||'Chưa kết nối được dịch vụ AI.')} Mở thêm 1 terminal tại thư mục dự án và chạy <code>npm run ai</code> (hoặc <code>python ai/server.py</code>).</span></div>`:'')+
  `<div class="cam-ai-grid"><div class="cam-ai-upload"><label class="field">Chọn ảnh kiểm tra (JPEG, PNG, WebP · tối đa 8 MB)<input type="file" id="cam-ai-file" accept="image/jpeg,image/png,image/webp"></label><input type="file" id="cam-ai-camera" accept="image/*" capture="environment" hidden><label class="cam-ai-check"><input type="checkbox" id="cam-ai-zalo" ${st?.zaloConfigured?'':'disabled'}><span>Gửi cảnh báo qua Zalo Bot ${st?.zaloConfigured?'(đã cấu hình trong .env)':'(tắt · chưa cấu hình token trong .env)'}</span></label><div class="cam-ai-actions"><button class="btn primary" data-action="analyze-upload" ${camAiBusy?'disabled':''}>${icon('brain',15)} ${camAiBusy?'Đang phân tích…':'Phân tích ảnh demo'}</button><button class="btn" data-action="analyze-phone-cam" ${camAiBusy?'disabled':''}>${icon('camera',15)} Chụp ảnh bằng ĐT</button><button class="btn" data-action="refresh-cam-ai">${icon('refresh',14)} Kiểm tra dịch vụ AI</button></div><p class="card-desc">Chế độ giám sát tự động ESP32-CAM: <strong>${st?.autoMonitor?'Đang bật (AI_AUTO_MONITOR=1)':'Đang tắt (bật bằng AI_AUTO_MONITOR=1 khi cắm cam)'}</strong>.</p></div><div class="cam-ai-result">${res?`<div class="cam-ai-res-head">${pill(res.count?`Phát hiện ${res.count} người`:'Không phát hiện người',res.count?'critical':'')}<span class="card-desc">${esc(res.detector||'AI')} · tin cậy ${Math.round((res.conf||0)*100)}% · ${res.ms||0} ms · ${res.source==='camera'?'Ảnh ESP32-CAM':'Ảnh demo tải lên'}</span></div><img class="cam-ai-preview" src="${res.image}" alt="Kết quả AI nhận diện người">`:`<div class="empty-state">${icon('eye',28)}<strong>Chưa có kết quả phân tích</strong><p>Chọn ảnh bất kỳ từ máy tính rồi bấm <em>Phân tích ảnh demo</em>, hoặc bấm <em>Phân tích AI</em> trên ảnh chụp bên dưới.</p></div>`}</div></div>`+
  (recent.length?`<div class="cam-ai-history"><h3>Lịch sử nhận diện gần đây (${recent.length})</h3><ul class="mini-events">${recent.slice(0,5).map(d=>`<li><i class="dot ${d.count?'red':'off'}"></i><div><strong>${d.count?`Phát hiện ${d.count} người (${Math.round((d.conf||0)*100)}%)`:'Không có người'}</strong><small>${dt(d.createdAt,true)} · ${esc(d.detector||'AI')} · ${d.source==='camera'?'ESP32-CAM':'Ảnh demo'}${d.filename?' ('+esc(d.filename)+')':''}</small></div></li>`).join('')}</ul></div>`:'')+
  `<p class="card-desc store-note">Ảnh chụp lưu trong <code>data/images</code>; kết quả nhận diện lưu trong collection <code>detections</code> của MongoDB.</p>`;
}
async function loadCameraAi(id){
 try{
  const d=await api('/api/camera/ai/status');
  camAiStatus=d;
  if(id===undefined||id===renderId){const el=$('#cam-ai-panel');if(el)el.innerHTML=camAiPanelBody();}
 }catch{
  camAiStatus={available:false,error:'Không kiểm tra được trạng thái dịch vụ AI.',recentDetections:[]};
  if(id===undefined||id===renderId){const el=$('#cam-ai-panel');if(el)el.innerHTML=camAiPanelBody();}
 }
}
function cameraView(){
 const lp=S.latest.laser,known=fresh('laser')&&lp?.quality==='valid'&&[0,1].includes(lp.value),cut=known&&lp.value===1;
 const sec=S.alerts.filter(a=>a.kind==='security').slice(0,4);
 return head('Camera & an ninh','Xem ESP32-CAM, lưu ảnh tại máy và nhận diện người bằng AI.',`<button class="btn" data-action="stream" ${!S.connection.camera?'disabled':''}>${icon('camera',15)} ${streaming?'Dừng xem':'Xem trực tiếp'}</button><button class="btn primary" data-action="capture" ${!S.connection.cameraCapture?'disabled':''}>${icon('download',15)} Chụp & lưu ảnh</button>`)+`<div class="camera-layout"><section class="card camera-card"><div class="card-head"><div><h2>ESP32-CAM · ${esc(S.settings.pondName)}</h2><p class="card-desc">${streaming?'Luồng MJPEG đi qua backend trên máy tính':'Ảnh đã lưu gần nhất · chưa mở luồng trực tiếp'}</p></div>${pill(streaming?'Đang yêu cầu stream':S.connection.camera?'Đã cấu hình':'Chưa kết nối',streaming?'':'neutral')}</div><div class="camera-large" id="camera-view">${streaming?'<img id="stream-image" src="/api/camera/stream" alt="Luồng ảnh trực tiếp từ ESP32-CAM"><span class="live-badge"><i class="dot red"></i> TRỰC TIẾP</span>':cameraPreview()}<div class="camera-overlay">${streaming?'Luồng MJPEG qua backend.':'Ảnh đã lưu · chưa mở luồng trực tiếp.'}</div></div><div class="cam-config"><span class="${S.connection.camera?'ok':''}">${icon(S.connection.camera?'circleCheck':'wifiOff',15)} Stream ${S.connection.camera?'đã cấu hình':'chưa cấu hình'}</span><span class="${S.connection.cameraCapture?'ok':''}">${icon(S.connection.cameraCapture?'circleCheck':'wifiOff',15)} Capture ${S.connection.cameraCapture?'đã cấu hình':'chưa cấu hình'}</span></div></section><aside class="security-col"><section class="card laser-card ${cut?'is-cut':known?'is-ok':''}"><div class="laser-icon">${icon(cut?'siren':known?'shield':'radar',30)}</div><small>Hàng rào laser · GPIO 27</small><h2>${!known?'Chưa rõ trạng thái':cut?'Tia laser bị cắt':'Tia laser thông suốt'}</h2><p>${lp?ago(lp.observedAt):'Chưa có dữ liệu'}${cut?' · còi trên ESP32 đang kêu (GPIO 25)':''}</p>${laserStatus()}</section><section class="card panel"><div class="subhead"><h2>Sự kiện an ninh</h2>${icon('siren',18)}</div>${sec.length?`<ul class="mini-events">${sec.map(a=>`<li class="${a.active?'is-active':''}"><i class="dot ${a.active?'red':'off'}"></i><div><strong>${esc(a.title)}</strong><small>${dt(a.createdAt,true)}${a.active?' · đang diễn ra':''}</small></div></li>`).join('')}</ul>`:'<p class="empty-small">Chưa ghi nhận sự kiện xâm nhập.</p>'}<button class="btn small" data-nav="alerts">Xem tất cả cảnh báo ${icon('arrow',14)}</button></section></aside></div><section class="card panel" id="cam-ai-panel">${camAiPanelBody()}</section><section class="card panel"><div class="subhead"><div><h2>Ảnh đã chụp</h2><p class="card-desc">${S.media.length} ảnh gần đây</p></div>${icon('camera',18)}</div>${S.media.length?`<div class="gallery">${S.media.map(m=>{const statusLabel=m.inferenceStatus==='completed'?(m.detectedCount?`Có ${m.detectedCount} người`:'Không có người'):'Chưa phân tích';return `<div class="gallery-item"><button class="gallery-open" data-media="${esc(m._id)}"><img src="/api/media/${encodeURIComponent(m._id)}" alt="Ảnh ao chụp lúc ${dt(m.capturedAt)}"><small>${dt(m.capturedAt,true)} · ${statusLabel}</small></button><button class="btn small gallery-ai-btn" data-analyze-media="${esc(m._id)}" ${camAiBusy?'disabled':''}>${icon('brain',13)} Phân tích AI</button></div>`;}).join('')}</div>`:`<div class="empty-state">${icon('camera',30)}<strong>Chưa có ảnh</strong><p>Cấu hình ESP32-CAM trong file .env rồi khởi động lại web.</p></div>`}</section>`+footer();
}
// ---------- Trang Phân tích & dự báo ----------
// Biểu đồ nhỏ của 6 mốc dự báo (chỉ vẽ giá trị mô hình trả về).
function forecastChart(m,key){
 const pts=m.forecasts.filter(p=>Number.isFinite(p.value));if(pts.length<2)return '';
 const W=600,H=170,vals=pts.map(p=>p.value);let a=Math.min(...vals),b=Math.max(...vals);const pad=Math.max((b-a)*.4,key==='ph'?.05:.3);a-=pad;b+=pad;
 const x=i=>50+i*(W-80)/(pts.length-1),y=v=>20+(1-(v-a)/(b-a))*110,d=key==='ph'?2:1,p=pts.map((q,i)=>[x(i),y(q.value)]);
 return `<svg class="forecast-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Biểu đồ ${pts.length} mốc dự báo thử nghiệm"><path class="grid" d="M50 130H${W-30}"/><path class="f-line" pathLength="1" d="${smoothPath(p)}"/>${p.map(([px,py],i)=>`<circle class="f-dot" cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="4.5"/><text class="f-val" x="${px.toFixed(1)}" y="${(py-12).toFixed(1)}" text-anchor="middle">${fmt(pts[i].value,d)}</text><text x="${px.toFixed(1)}" y="${H-12}" text-anchor="middle">${new Intl.DateTimeFormat('vi-VN',{hour:'2-digit',minute:'2-digit',hourCycle:'h23',timeZone:'Asia/Ho_Chi_Minh'}).format(new Date(pts[i].targetAt))}</text>`).join('')}</svg>`;
}
// Thẻ dự báo nhiệt độ bằng LSTM bản 2 (server tính sẵn trong S.lstm; web chỉ hiển thị, không gửi lệnh).
function lstmCard(){
 const f=S.lstm;if(!f)return '';
 const st={ready:['Sẵn sàng',''],insufficient_history:['Chưa đủ lịch sử','warning'],stale:['Dữ liệu cũ','warning'],no_model:['Chưa có mô hình','neutral'],no_data:['Chưa có dữ liệu','neutral']}[f.status]||[f.status,'neutral'];
 const m=f.model,mae=m?.testMAE,trend=m?.trendTestMAE,naive=m?.naiveTestMAE;
 const cols=f.status==='ready'?f.forecasts:(f.fallback?.forecasts||[]);
 const stats=cols.length?`<div class="stat-row">${cols.map((p,i)=>`<div class="card small-stat"><small>Sau ${p.minutes} phút · lúc ${dt(p.targetAt)}</small><strong>${fmt(p.value,2)}<span> °C</span></strong><span>${f.status==='ready'&&mae?`Sai số TB trên test: ${fmt(mae[i],3)} °C`:'Dự phòng: xu hướng 1 giờ'}</span></div>`).join('')}</div>`:'';
 const maxMae=naive?Math.max(...naive,...mae,...trend):1;
 const bars=m?`<div class="bars">${[['LSTM bản 2',mae[2],'better'],['Xu hướng tuyến tính',trend[2],'naive'],['Giữ giá trị cuối',naive[2],'naive']].map(([l,v,c])=>`<div class="bar-row"><span>${l}</span><div class="bar"><i class="${c}" style="width:${(v/maxMae*100).toFixed(1)}%"></i></div><b>${fmt(v,3)}</b></div>`).join('')}</div><p class="card-desc">Sai số tuyệt đối trung bình (°C) của dự báo 60 phút trên ${m.testSamples} mẫu test của bộ dữ liệu nguồn.</p>`:'';
 return `<section class="card panel"><div class="subhead"><div><h2>Dự báo nhiệt độ nước bằng LSTM</h2><p class="card-desc">${m?`Học từ ${m.historyPoints*m.stepMinutes/60} giờ gần nhất (${m.stepMinutes} phút/điểm) · dự báo 15, 30, 60 phút`:'Mô hình học sâu chạy trực tiếp trên máy chủ web'}</p></div>${pill(st[0],st[1])}</div>${f.basedOn?`<p class="card-desc">Dữ liệu mới nhất: ${dt(f.basedOn,true)}${f.interpolatedPoints?` · nội suy ${f.interpolatedPoints} ô 5 phút bị thiếu`:''}</p>`:''}${stats}<div class="notice ${f.status==='ready'?'':'amber'}">${icon(f.status==='ready'?'circleCheck':'alert',15)}<span>${esc(f.message)}</span></div>${bars}${m?`<div class="notice amber">${icon('alert',15)}<span>${esc(m.limitation)}</span></div>`:''}<p class="card-desc"><a href="/phat-lai.html" target="_blank" rel="noopener">Xem phát lại dự báo trên dữ liệu thật →</a></p></section>`;
}
function aiView(){
 const m=S.models.find(x=>x.metric===aiMetric),valid=m?.validation,d=aiMetric==='ph'?2:1;
 const worse=valid&&valid.mae>valid.naiveMAE,maxMae=valid?Math.max(valid.mae,valid.naiveMAE)||1:1;
 const road=[['database','Dữ liệu gốc','Lưu dữ liệu gốc và thông tin hiệu chuẩn.'],['refresh','Làm sạch','Làm sạch, chia tập theo thời gian.'],['chart','So sánh','So sánh baseline với mô hình nâng cao.'],['cloudSun','Thời tiết','Thêm lịch sử thời tiết có tại thời điểm dự báo.'],['activity','Giám sát','Theo dõi sai số, drift và phiên bản model.']];
 return head('Phân tích & dự báo','Bắt đầu với mô hình nền và kiểm tra sai số trước khi mở rộng học máy.')+lstmCard()+`<section class="card ai-hero"><div class="hero-glow" aria-hidden="true"></div><div class="ai-top"><div><span class="eyebrow">${icon('brain',14)} Baseline · hồi quy tuyến tính theo thời gian</span><h2>Dự báo 6 mốc trong 3 giờ tiếp theo</h2><p class="card-desc">Yêu cầu ít nhất 60 điểm hợp lệ trải dài tối thiểu 3 giờ; dữ liệu mới nhất không quá 30 phút.</p></div>${pill(S.mode==='demo'?'Học từ dữ liệu giả':'Dữ liệu ThingsBoard',S.mode==='demo'?'warning':'')}</div><div class="toolbar ai-toolbar"><label class="field">Chỉ số dự báo<select id="ai-metric">${Object.entries(labels).map(([k,l])=>`<option value="${k}" ${k===aiMetric?'selected':''}>${l}</option>`).join('')}</select></label><button class="btn primary" data-action="train">${icon('brain',15)} Huấn luyện baseline</button></div></section>${m?`<div class="stat-row">${[['Số điểm hợp lệ',m.sampleCount,'',`${valid.trainCount} train / ${valid.testCount} test`],['MAE trên tập test',fmt(valid.mae,3),units[aiMetric],'Sai số tuyệt đối trung bình'],['MAE giữ giá trị cuối',fmt(valid.naiveMAE,3),units[aiMetric],'Mốc so sánh đơn giản']].map(([l,v,u,s])=>`<div class="card small-stat"><small>${l}</small><strong>${v}<span> ${u}</span></strong><span>${s}</span></div>`).join('')}</div><div class="ai-grid"><section class="card panel"><div class="subhead"><div><h2>So sánh sai số</h2><p class="card-desc">Thanh ngắn hơn = sai số thấp hơn</p></div>${icon('gauge',18)}</div><div class="bars"><div class="bar-row"><span>Baseline tuyến tính</span><div class="bar"><i class="${worse?'worse':'better'}" style="width:${(valid.mae/maxMae*100).toFixed(1)}%"></i></div><b>${fmt(valid.mae,3)}</b></div><div class="bar-row"><span>Giữ giá trị cuối</span><div class="bar"><i class="naive" style="width:${(valid.naiveMAE/maxMae*100).toFixed(1)}%"></i></div><b>${fmt(valid.naiveMAE,3)}</b></div></div><div class="notice ${worse?'amber':''}">${icon(worse?'alert':'circleCheck',15)}<span>${worse?'Baseline đang kém hơn cách giữ nguyên giá trị cuối trên tập test.':'Baseline có MAE thấp hơn hoặc bằng cách giữ giá trị cuối trên tập test này.'} Chưa đủ để kết luận khả năng dự báo ngoài thực tế.</span></div><p class="card-desc">Huấn luyện lúc ${dt(m.trainedAt,true)} · tách theo thời gian 80/20.</p></section><section class="card panel"><div class="subhead"><div><h2>Giá trị ước tính</h2><p class="card-desc">${m.source==='demo'?'Từ dữ liệu giả':'Thử nghiệm'} · ${labels[aiMetric]} (${units[aiMetric]})</p></div>${icon('chart',18)}</div>${forecastChart(m,aiMetric)}<details class="mini-table"><summary>Xem bảng số</summary><div class="table-wrap"><table><thead><tr><th>THỜI ĐIỂM DỰ BÁO</th><th>GIÁ TRỊ ƯỚC TÍNH</th><th>LOẠI</th></tr></thead><tbody>${m.forecasts.map(p=>`<tr><td>${dt(p.targetAt,true)}</td><td>${fmt(p.value,d)} ${units[aiMetric]}</td><td>${m.source==='demo'?'Từ dữ liệu giả':'Thử nghiệm'}</td></tr>`).join('')}</tbody></table></div></details></section></div>`:`<section class="card panel"><div class="empty-state">${icon('brain',32)}<strong>Chưa huấn luyện mô hình cho chỉ số này</strong><p>Chọn chỉ số rồi bấm Huấn luyện baseline. Kết quả và sai số sẽ hiện ở đây.</p></div></section>`}<section class="card panel"><div class="subhead"><div><h2>Lộ trình học máy</h2><p class="card-desc">Các bước trước khi tin vào một mô hình</p></div>${icon('link',18)}</div><ol class="flow flow-5">${road.map(([i,t,dd],n)=>`<li><span class="flow-icon">${icon(i,20)}</span><span class="flow-num">0${n+1}</span><strong>${t}</strong><p>${dd}</p></li>`).join('')}</ol><div class="notice amber">${icon('alert',15)}<span>Độ ẩm tại ao chưa có cảm biến. Độ ẩm Open-Meteo là độ ẩm không khí từ nguồn thời tiết, được lưu riêng.</span></div><div class="notice">${icon('sliders',15)}<span>Các dự báo không tự bật bơm / quạt. Mô hình tuyến tính chỉ là mốc so sánh, chưa mô hình hóa ảnh hưởng của mưa đến pH.</span></div></section>`+footer();
}
// ---------- Trang Cài đặt ----------
function settingsView(){
 const s=S.settings,theme=document.documentElement.dataset.theme==='dark'?'dark':'light';
 const field=(k,l,min,max,val,unit)=>`<label class="field">${l}<span class="input-unit"><input name="${k}" type="number" min="${min}" max="${max}" step="0.1" required value="${val}"><em>${unit}</em></span></label>`;
 const conn=[['ThingsBoard','wifi',S.mode==='demo'?'Mô phỏng':S.connection.connected?'Đã kết nối':'Chưa kết nối',S.connection.connected?'':'warning','REST API đồng bộ telemetry và RPC hai chiều. Thông tin xác thực chỉ đặt trong .env tại backend.'],['MongoDB','database',S.connection.database,S.mode==='demo'?'neutral':'','Chế độ live bắt buộc có MongoDB; không tự chuyển sang RAM khi cơ sở dữ liệu lỗi.'],['ESP32-CAM','camera',S.connection.camera?'Đã cấu hình':'Chưa cấu hình','neutral','CAMERA_STREAM_URL: http://IP_CAM:81/stream<br>CAMERA_CAPTURE_URL: http://IP_CAM/capture'],['Truy cập','lock',S.auth?.pin?'Đăng nhập bằng PIN':'Trên máy này',S.auth?.pin?'':'neutral','Mở cho điện thoại cùng Wi-Fi: đặt HOST=0.0.0.0 và APP_PIN trong .env (xem README).']];
 return head('Cài đặt không gian','Cấu hình ao, ngưỡng theo dõi và các kết nối của hệ thống.')+`<div class="settings-layout"><form id="settings-form" class="settings-form"><section class="card panel set-group"><div class="subhead"><div><h2>${icon('shrimp',18)} Thông tin ao</h2><p class="card-desc">Tên hiển thị và vị trí để lấy dự báo thời tiết</p></div>${pill(S.mode==='demo'?'Lưu tạm trong RAM':'Lưu MongoDB',S.mode==='demo'?'warning':'')}</div><div class="form-grid"><label class="field full">Tên ao<input name="pondName" value="${esc(s.pondName)}" maxlength="80" required></label><label class="field">Vĩ độ<input name="latitude" type="number" step="any" min="-90" max="90" placeholder="Nhập vĩ độ của ao" value="${s.latitude??''}"></label><label class="field">Kinh độ<input name="longitude" type="number" step="any" min="-180" max="180" placeholder="Nhập kinh độ của ao" value="${s.longitude??''}"></label></div><p class="card-desc">Tọa độ chỉ gửi đến Open-Meteo khi bạn bấm lấy dự báo.</p></section><section class="card panel set-group"><div class="subhead"><div><h2>${icon('droplets',18)} Ngưỡng chất lượng nước</h2><p class="card-desc">Chỉ thay đổi cảnh báo của web</p></div></div><div class="form-grid three">${field('tempMin','Nhiệt độ thấp',-10,80,s.thresholds.tempMin,'°C')}${field('tempMax','Nhiệt độ cao',-10,80,s.thresholds.tempMax,'°C')}${field('turbMax','Độ đục cao',0,100,s.thresholds.turbMax,'%')}${field('phMin','pH thấp',0,14,s.thresholds.phMin,'pH')}${field('phMax','pH cao',0,14,s.thresholds.phMax,'pH')}</div><div class="notice">${icon('alert',15)}<span>Firmware ESP32 vẫn dùng ngưỡng được nạp sẵn (pH 6.5–8.5, nhiệt độ 26–32 °C, độ đục 60 %). Đặt ngưỡng web khác firmware thì web và Zalo có thể báo khác nhau.</span></div></section><section class="card panel set-group"><div class="subhead"><div><h2>${icon('cloudSun',18)} Ngưỡng cảnh báo thời tiết</h2><p class="card-desc">So với dự báo 24 giờ tới</p></div></div><div class="form-grid three">${field('rainMm','Mưa lớn',1,200,s.weather.rainMm,'mm/h')}${field('windKmh','Gió mạnh',1,300,s.weather.windKmh,'km/h')}${field('hotC','Nắng nóng',0,60,s.weather.hotC,'°C')}</div></section><div class="save-bar"><p class="dirty-note" id="dirty-note" role="status"></p><button type="submit" class="btn primary">${icon('check',15)} Lưu cài đặt</button></div></form><aside class="settings-side"><section class="card panel"><div class="subhead"><h2>Giao diện</h2>${icon('sun',18)}</div><div class="seg" role="radiogroup" aria-label="Chọn giao diện"><button type="button" data-theme-pick="light" role="radio" aria-checked="${theme==='light'}" class="${theme==='light'?'on':''}">${icon('sun',16)} Sáng</button><button type="button" data-theme-pick="dark" role="radio" aria-checked="${theme==='dark'}" class="${theme==='dark'?'on':''}">${icon('moon',16)} Tối</button></div><p class="card-desc">Lựa chọn lưu trên trình duyệt của thiết bị này.</p></section><section class="card panel"><div class="subhead"><h2>Kết nối hệ thống</h2>${icon('link',18)}</div>${conn.map(([n,i,st,c,d])=>`<div class="integration"><div class="integration-head"><strong><span class="int-icon">${icon(i,16)}</span>${n}</strong>${pill(st,c)}</div><p>${d}</p></div>`).join('')}<details><summary>Chi tiết cấu hình</summary><pre class="code-block">APP_MODE=live\nMONGODB_URI=mongodb://127.0.0.1:27017\nTB_URL=https://thingsboard.cloud\nTB_DEVICE_ID=…\nTB_USERNAME=…\nTB_PASSWORD=…</pre><p class="card-desc">Không phải device access token. Chỉ nhập bí mật trên máy của nhóm, sau đó khởi động lại backend. Đọc README để cài MongoDB và kiểm tra vùng ThingsBoard.</p></details></section></aside></div><details class="card panel"><summary>Kỹ thuật · Cấu trúc lưu trữ</summary><div class="subhead"><div><h2>Thiết kế MongoDB</h2><p class="card-desc">19 collections · mở rộng nhiều ao, camera và học máy</p></div>${icon('database',20)}</div><div class="schema-grid" id="schema-grid">Đang tải cấu trúc…</div></details>`+footer();
}
async function render(){
 syncURL();const id=++renderId,main=$('#main'),enter=enterNext;enterNext=false;
 main.innerHTML=({overview,history:historyView,controls:controlsView,alerts:alertsView,weather:weatherView,camera:cameraView,ai:aiView,settings:settingsView}[page])();
 // Hiệu ứng chuyển trang chỉ chạy khi đổi trang, không chạy lại sau mỗi lệnh / đồng bộ.
 if(enter&&!reduceMotion()){shown={};main.classList.remove('page-enter');void main.offsetWidth;main.classList.add('page-enter');clearTimeout(enterTimer);enterTimer=setTimeout(()=>main.classList.remove('page-enter'),1400);}
 chrome();
 if(page==='overview'){animateNumbers();loadSpark(true).then(ok=>{if(ok&&id===renderId)patchMetrics();});const key=metric+'|'+chartSession;await loadChart(id,enter||key!==lastChartKey);lastChartKey=key;}
 if(page==='history')await loadHistory(id,true);if(page==='settings'){try{const d=await api('/api/schema');if(id===renderId)$('#schema-grid').innerHTML=d.collections.map(c=>`<div class="schema-item"><code>${c.name}</code><p>${c.purpose}</p></div>`).join('');}catch(e){toast(e.message,true);}}if(page==='camera'){loadCameraAi(id);if(streaming){const im=$('#stream-image');im.addEventListener('error',()=>{streaming=false;$('#camera-view').innerHTML='<div class="empty-state"><strong>Không mở được luồng camera</strong><p>Kiểm tra nguồn ESP32-CAM, IP, cổng 81 và kết nối mạng.</p></div>';toast('Không kết nối được ESP32-CAM.',true);});}}
}
function go(p){if($('#settings-form')?.dataset.dirty==='true'&&!window.confirm('Bạn có thay đổi chưa lưu. Rời trang mà không lưu?'))return;if(!navs.some(n=>n[0]===p))return;if(page==='camera'&&p!=='camera')streaming=false;enterNext=page!==p;page=p;historyPage=1;if(hours===720&&p==='overview')hours=24;if(p==='overview'&&!['temp','ph','turb'].includes(metric))metric='temp';render();$('.sidebar').classList.remove('open');if(lenis)lenis.scrollTo(0,{immediate:true});else window.scrollTo({top:0});}
// Màu đường biểu đồ theo chỉ số (khớp màu thẻ chỉ số).
const chartColor={temp:'var(--brand)',ph:'var(--blue)',turb:'var(--amber)'};
async function loadChart(id,animate=false){
 try{
  const requestedMetric=metric,result=await api(`/api/sessions?metric=${requestedMetric}`);
  if(id!==renderId)return;
  const selected=paintSessionControls(result);
  if(!selected){$('#chart-area').innerHTML='<div class="empty-state">Không có đợt đo để hiển thị.</div>';$('#chart-meta').textContent='Tra cứu các đợt trong 7 ngày gần nhất, tối đa 50.000 bản ghi/chỉ số.';return;}
  const d=await api(`/api/history?metric=${requestedMetric}&start=${selected.startTs}&end=${selected.endTs}&limit=50000`);
  if(id!==renderId)return;
  const duration=selected.endTs-selected.startTs,pad=Math.max(30000,duration*.035);
  const start=Math.max(0,selected.startTs-pad),end=selected.endTs+pad;
  $('#chart-area').innerHTML=chartSVG(d.rows,requestedMetric,start,end,animate&&!reduceMotion());
  $('#chart-meta').textContent=`${units[requestedMetric]} · ${d.rows.length.toLocaleString('vi-VN')} bản ghi của đợt này · ${S.mode==='demo'?'mô phỏng':'ThingsBoard'} · ngắt đợt khi gián đoạn > 5 phút${d.truncated?' · đã chạm giới hạn 50.000 điểm':''}`;
  attachChartHover(d.rows,requestedMetric,start,end);
 }catch(e){if(id===renderId){$('#chart-area').innerHTML=`<div class="empty-state">${esc(e.message)}</div>`;$('#chart-meta').textContent='Không tải được đợt đo. Kiểm tra backend đã cập nhật và kết nối MongoDB.';}}
}
// Gắn đường dò + khung giá trị cho biểu đồ đang hiển thị (dùng chung cho Tổng quan và Lịch sử).
function attachChartHover(rows,key,start,end){
  const svg=$('#series-chart');if(!svg||!rows.length)return;
  const times=rows.map(r=>+new Date(r.observedAt)),vb=svg.viewBox.baseVal,plotSpan=vb.width-70,min=+svg.dataset.min,max=+svg.dataset.max;
  const X=t=>48+(t-start)/(end-start)*plotSpan,Y=v=>180-(v-min)/(max-min)*150;
  const nearest=t=>{let lo=0,hi=times.length-1;while(lo<hi){const m=(lo+hi)>>1;if(times[m]<t)lo=m+1;else hi=m;}return lo>0&&Math.abs(times[lo-1]-t)<Math.abs(times[lo]-t)?lo-1:lo;};
  const cross=svg.querySelector('.cross'),dot=svg.querySelector('.cross-dot'),tip=$('.chart-tip'),wrap=$('#chart-area');
  const show=idx=>{
   const p=rows[idx],ok=p.quality==='valid'&&Number.isFinite(p.value),px=X(times[idx]),py=ok?Y(p.value):105;
   cross.setAttribute('x1',px);cross.setAttribute('x2',px);dot.setAttribute('cx',px);dot.setAttribute('cy',py);dot.style.opacity=ok?'':'0';svg.classList.add('hovering');
   tip.innerHTML=`<small>${esc(stamp(p.observedAt))}</small><b>${ok?fmt(p.value,key==='ph'?2:1)+' '+units[key]:'Thiếu / lỗi dữ liệu'}</b>`;
   const r=svg.getBoundingClientRect(),w=wrap.getBoundingClientRect(),left=r.left-w.left+px/vb.width*r.width,top=r.top-w.top+py/vb.height*r.height;
   tip.style.display='block';tip.style.left=Math.max(tip.offsetWidth/2+4,Math.min(w.width-tip.offsetWidth/2-4,left))+'px';tip.style.top=Math.max(tip.offsetHeight+18,top)+'px';
  };
  let idx=times.length-1;
  svg.addEventListener('keydown',e=>{if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;e.preventDefault();idx=e.key==='Home'?0:e.key==='End'?times.length-1:Math.max(0,Math.min(times.length-1,idx+(e.key==='ArrowRight'?1:-1)));show(idx);tip.setAttribute('role','status');});
  svg.addEventListener('pointermove',e=>{const r=svg.getBoundingClientRect(),vx=(e.clientX-r.left)/r.width*vb.width,t=start+Math.max(0,Math.min(1,(vx-48)/plotSpan))*(end-start);idx=nearest(t);show(idx);});
  const hide=()=>{svg.classList.remove('hovering');tip.style.display='none';};
  svg.addEventListener('pointerleave',hide);svg.addEventListener('blur',hide);
}
// Đường cong mượt kiểu "monotone": đi qua đúng từng điểm đo, không vọt quá giá trị thật giữa 2 điểm.
function smoothPath(pts){
 const f=v=>v.toFixed(1);
 if(pts.length<3)return pts.map(([x,y],i)=>(i?'L':'M')+f(x)+','+f(y)).join(' ');
 const n=pts.length,dx=[],m=[],t=new Array(n);
 for(let i=0;i<n-1;i++){dx[i]=pts[i+1][0]-pts[i][0];m[i]=dx[i]>0?(pts[i+1][1]-pts[i][1])/dx[i]:0;}
 t[0]=m[0];t[n-1]=m[n-2];
 for(let i=1;i<n-1;i++)t[i]=m[i-1]*m[i]<=0?0:3*(dx[i-1]+dx[i])/((2*dx[i]+dx[i-1])/m[i-1]+(dx[i]+2*dx[i-1])/m[i]);
 let d=`M${f(pts[0][0])},${f(pts[0][1])}`;
 for(let i=0;i<n-1;i++){const h=dx[i]/3;d+=dx[i]<=0?` L${f(pts[i+1][0])},${f(pts[i+1][1])}`:` C${f(pts[i][0]+h)},${f(pts[i][1]+t[i]*h)} ${f(pts[i+1][0]-h)},${f(pts[i+1][1]-t[i+1]*h)} ${f(pts[i+1][0])},${f(pts[i+1][1])}`;}
 return d;
}
function chartSVG(rows,key,start,end,animate=false){
 const good=rows.filter(p=>p.quality==='valid'&&Number.isFinite(p.value));
 if(!good.length)return '<div class="empty-state">Đợt này chưa có giá trị hợp lệ cho chỉ số đang chọn.</div>';
 let min=Math.min(...good.map(p=>p.value)),max=Math.max(...good.map(p=>p.value)),pad=Math.max((max-min)*.35,key==='ph'?.05:.3);const bounds=waterBounds(key,S.settings.thresholds);min=Math.min(min-pad,bounds[0]??min);max=Math.max(max+pad,bounds[1]??max);
 const plotWidth=Math.max(310,$('#chart-area')?.clientWidth-32||760),plotSpan=plotWidth-70,ticks=plotWidth<500?3:6;const x=t=>48+(new Date(t)-start)/(end-start)*plotSpan,y=v=>180-(v-min)/(max-min)*150;
 const segments=[];let current=[],previous=null;
 // Chia đoạn trước khi lấy bớt điểm: dữ liệu thiếu không biến thành đường nối giả.
 for(const p of rows){
  if(p.quality!=='valid'||!Number.isFinite(p.value)){if(current.length)segments.push(current);current=[];previous=null;continue;}
  if(previous&&new Date(p.observedAt)-new Date(previous.observedAt)>300000){if(current.length)segments.push(current);current=[];}
  current.push([x(p.observedAt),y(p.value)]);previous=p;
 }
 if(current.length)segments.push(current);
 const sampled=segments.map(seg=>envelope(seg)),lineColor=chartColor[key]||'var(--brand)',draw=animate?' draw':'';
 const boundsY=bounds.map(v=>v===null?null:y(v));
 const band=boundsY.every(v=>v!==null)?`<rect class="band" x="48" y="${boundsY[1]}" width="${plotSpan}" height="${boundsY[0]-boundsY[1]}" rx="6"/><path class="band-edge" d="M48 ${boundsY[0]}H${plotWidth-22} M48 ${boundsY[1]}H${plotWidth-22}"/>`:'';
 const anomalies=sampled.flat().filter(p=>p[1]<boundsY[1]||p[1]>boundsY[0]).map(p=>`<circle class="pt-out" cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="3.5"/>`).join('');
 const path=sampled.filter(seg=>seg.length>1).map(smoothPath).join(' ');
 const fill=sampled.filter(seg=>seg.length>1).map(seg=>smoothPath(seg)+` L${seg.at(-1)[0].toFixed(1)},180 L${seg[0][0].toFixed(1)},180 Z`).join(' ');
 const dots=sampled.filter(seg=>seg.length===1).map(seg=>`<circle class="pt-single" cx="${seg[0][0]}" cy="${seg[0][1]}" r="3.5"/>`).join('');
 const tick=t=>end-start>=86400000?dt(t,true):new Intl.DateTimeFormat('vi-VN',{hour:'2-digit',minute:'2-digit',...(end-start<600000?{second:'2-digit'}:{}),hourCycle:'h23',timeZone:'Asia/Ho_Chi_Minh'}).format(new Date(t));
 const dg=key==='ph'?2:1;
 return `<div class="chart-summary"><span>Thấp nhất <b>${fmt(Math.min(...good.map(p=>p.value)),2)}</b></span><span>Cao nhất <b>${fmt(Math.max(...good.map(p=>p.value)),2)}</b></span><span>Trung bình <b>${fmt(good.reduce((a,p)=>a+p.value,0)/good.length,2)}</b></span></div><p class="threshold-caption"><span><i class="k-band"></i>Vùng ngưỡng cài đặt hiện tại</span><span><i class="k-out"></i>Điểm vượt ngưỡng</span></p><div class="chart-tip"></div><svg tabindex="0" class="chart" id="series-chart" data-min="${min}" data-max="${max}" style="--line:${lineColor}" viewBox="0 0 ${plotWidth} 220" role="img" aria-label="Biểu đồ ${esc(labels[key])}, một đợt đo, ${good.length} điểm hợp lệ. Dùng phím mũi tên để xem từng điểm."><defs><linearGradient id="chart-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" style="stop-color:${lineColor};stop-opacity:.24"/><stop offset="100%" style="stop-color:${lineColor};stop-opacity:0"/></linearGradient></defs>${band}${Array.from({length:4},(_,i)=>{const yy=30+i*50;return `<path class="grid" d="M48 ${yy}H${plotWidth-22}"/><text x="4" y="${yy+4}">${fmt(max-i*(max-min)/3,dg)}</text>`;}).join('')}<path class="chart-area${draw}" d="${fill}"/><path class="chart-line${draw}" pathLength="1" d="${path}"/>${dots}${anomalies}<line class="cross" x1="0" x2="0" y1="24" y2="184"/><circle class="cross-dot" r="5.5" cx="0" cy="0"/>${Array.from({length:ticks},(_,i)=>`<text x="${48+i*plotSpan/(ticks-1)}" y="207" text-anchor="${i===0?'start':i===ticks-1?'end':'middle'}">${tick(start+i*(end-start)/(ticks-1))}</text>`).join('')}</svg>`;
}

async function loadHistory(id,animate=false){try{const {start,end}=nowRange(),d=await api(`/api/history?metric=${metric}&start=${start}&end=${end}&limit=50000`);if(id!==renderId)return;lastRows=d.rows.slice().reverse();paintHistory(d.truncated);paintHistoryStats(d.rows);
 // Biểu đồ cả khoảng đã chọn, cùng nguồn dữ liệu với bảng (thiếu dữ liệu thì đứt đoạn, không nối giả).
 $('#chart-area').innerHTML=d.rows.length?chartSVG(d.rows,metric,start,end,animate&&!reduceMotion()):`<div class="empty-state">Không có dữ liệu để vẽ trong khoảng này.</div>`;attachChartHover(d.rows,metric,start,end);
 $('#chart-meta').textContent=`${units[metric]} · ${d.rows.length.toLocaleString('vi-VN')} bản ghi · ${S.mode==='demo'?'mô phỏng':'ThingsBoard'} · đứt đoạn khi gián đoạn > 5 phút${d.truncated?' · đã chạm giới hạn 50.000 điểm':''}`;
}catch(e){if(id===renderId){$('#history-table').innerHTML=`<div class="empty-state">${esc(e.message)}</div>`;$('#chart-area').innerHTML='';}}}
// Thống kê nhanh của khoảng đang xem — tính từ chính các bản ghi đã tải.
function paintHistoryStats(rows){
 const good=rows.filter(p=>p.quality==='valid'&&Number.isFinite(p.value)),vals=good.map(p=>p.value),d=metric==='ph'?2:1,[lo,hi]=waterBounds(metric,S.settings.thresholds);
 const out=lo===null?null:good.filter(p=>p.value<lo||p.value>hi).length;
 const cells=[['Số bản ghi',rows.length.toLocaleString('vi-VN'),`${(rows.length-good.length).toLocaleString('vi-VN')} thiếu / lỗi`],['Thấp nhất',vals.length?fmt(Math.min(...vals),d):'—',units[metric]],['Cao nhất',vals.length?fmt(Math.max(...vals),d):'—',units[metric]],['Trung bình',vals.length?fmt(vals.reduce((a,v)=>a+v,0)/vals.length,d):'—',units[metric]],['Ngoài ngưỡng',out===null?'—':out.toLocaleString('vi-VN'),lo===null?'chưa có ngưỡng':`ngưỡng ${fmt(lo,d)} – ${fmt(hi,d)}`]];
 const el=$('#history-stats');if(el)el.innerHTML=cells.map(([l,v,s],i)=>`<div class="hstat ${i===4&&out?'warn':''}"><small>${l}</small><b>${v}</b><span>${s}</span></div>`).join('');
}
function paintHistory(truncated=false){const size=20,max=Math.max(1,Math.ceil(lastRows.length/size));historyPage=Math.min(historyPage,max);const rows=lastRows.slice((historyPage-1)*size,historyPage*size),[lo,hi]=waterBounds(metric,S.settings.thresholds);$('#history-table').innerHTML=rows.length?`<div class="table-wrap"><table><thead><tr><th>THỜI ĐIỂM ĐO</th><th>THIẾT BỊ</th><th>CHỈ SỐ</th><th>GIÁ TRỊ</th><th>CHẤT LƯỢNG</th><th>NGUỒN</th></tr></thead><tbody>${rows.map(p=>{const outside=p.quality==='valid'&&lo!==null&&(p.value<lo||p.value>hi);return `<tr><td>${dt(p.observedAt,true)}</td><td>ESP32-01</td><td>${labels[p.metric]}</td><td><span class="val ${outside?'out':''}" ${outside?'title="Ngoài ngưỡng cài đặt"':''}>${p.value===null?'null':fmt(p.value,p.metric==='ph'?2:1)} ${units[p.metric]}</span></td><td>${pill(p.quality==='valid'?'Hợp lệ':p.quality==='missing'?'Thiếu':'Không hợp lệ',p.quality==='valid'?'':'warning')}</td><td>${p.source==='demo'?'Mô phỏng':'ThingsBoard'}</td></tr>`;}).join('')}</tbody></table></div><div class="pagination"><span>${lastRows.length.toLocaleString('vi-VN')} bản ghi${truncated?' · chạm giới hạn 50.000':''}</span><button class="btn small" data-page="-1" ${historyPage<=1?'disabled':''}>${icon('chevronLeft',15)} Trước</button><span class="page-num">${historyPage} / ${max}</span><button class="btn small" data-page="1" ${historyPage>=max?'disabled':''}>Sau ${icon('chevron',15)}</button></div>`:`<div class="empty-state">${icon('database',28)}<strong>Chưa có dữ liệu ${labels[metric].toLowerCase()}</strong><p>${metric==='humidity'?'Mạch hiện tại chưa có cảm biến độ ẩm tại ao.':'Thử chọn khoảng thời gian khác hoặc kiểm tra đồng bộ.'}</p></div>`;}
let seenAlertIds=null;
function notifyNewSecurityAlerts(alerts){
 const activeSec=(alerts||[]).filter(a=>a.active&&a.kind==='security');
 if(seenAlertIds===null){seenAlertIds=new Set(activeSec.map(a=>a._id));return;}
 for(const a of activeSec){
  if(seenAlertIds.has(a._id))continue;
  seenAlertIds.add(a._id);
  toast(`⚠️ ${a.title} · ${a.detail}`,true);
  if('Notification' in window&&Notification.permission==='granted'){try{new Notification(a.title,{body:a.detail,icon:'/icon-192.png'});}catch{}}
 }
}
async function refresh(shouldRender=true){try{S=await api('/api/state');pollFailures=0;if($('#connection-lost'))$('#connection-lost').hidden=true;notifyNewSecurityAlerts(S.alerts);chrome();if(shouldRender)await render();}catch(e){if(locked)return;pollFailures++;chrome();let banner=$('#connection-lost');if(!banner){banner=document.createElement('div');banner.id='connection-lost';banner.className='error-banner';banner.setAttribute('role','alert');$('#main').prepend(banner);}banner.hidden=false;banner.textContent='Mất kết nối backend · Dữ liệu đang hiển thị là dữ liệu cũ. Điều khiển đã khóa.';if(pollFailures===1)toast('Mất kết nối backend. Dữ liệu đang hiển thị có thể đã cũ.',true);const rows=$('#control-rows');if(rows)rows.querySelectorAll('button').forEach(b=>b.disabled=true);if(page==='overview'){const t=document.createElement('div');t.innerHTML=overview();for(const selector of ['.system-status','.water-metrics']){if($(selector))morph($(selector),t.querySelector(selector));}}}}
document.addEventListener('click',async e=>{
 if(e.target.closest('#theme-toggle')){setTheme(document.documentElement.dataset.theme==='dark'?'light':'dark');return;}
 const pick=e.target.closest('[data-theme-pick]');if(pick){setTheme(pick.dataset.themePick);$$('[data-theme-pick]').forEach(b=>{const on=b===pick;b.classList.toggle('on',on);b.setAttribute('aria-checked',on);});return;}
 if(e.target.closest('.scrim')){$('.sidebar').classList.remove('open');return;}
 const nav=e.target.closest('[data-nav]');if(nav){go(nav.dataset.nav);return;}
 if(e.target.closest('#menu')){$('.sidebar').classList.toggle('open');return;}
 const latest=e.target.closest('[data-session-latest]'),step=e.target.closest('[data-session-step]');
 if(latest||step){
  if(latest)chartSession='latest';
  else{const index=chartSession==='latest'?chartSessions.length-1:chartSessions.findIndex(x=>x.id===chartSession);const next=index+Number(step.dataset.sessionStep);if(index<0||next<0||next>=chartSessions.length)return;chartSession=next===chartSessions.length-1?'latest':chartSessions[next].id;}
  render();return;
 }
 const mh=e.target.closest('[data-metric]');if(mh){metric=mh.dataset.metric;render();return;}
 const filter=e.target.closest('[data-filter]');if(filter){alertFilter=filter.dataset.filter;render();return;}
 const pg=e.target.closest('[data-page]');if(pg){historyPage+=+pg.dataset.page;paintHistory();return;}
 const media=e.target.closest('[data-media]');if(media){$('#dialog-content').innerHTML=`<img src="/api/media/${encodeURIComponent(media.dataset.media)}" alt="Ảnh từ ESP32-CAM">`;$('#detail-dialog').showModal();return;}
 const analyzeMedia=e.target.closest('[data-analyze-media]');if(analyzeMedia){if(camAiBusy)return;camAiBusy=true;analyzeMedia.disabled=true;toast('Đang phân tích ảnh bằng AI…');try{camAiResult=await api('/api/camera/analyze',{mediaId:analyzeMedia.dataset.analyzeMedia,zalo:false});toast(camAiResult.count?`Phát hiện ${camAiResult.count} người (${Math.round(camAiResult.conf*100)}%).`:'Không phát hiện người trong ảnh.');await loadCameraAi();await refresh();$('#cam-ai-panel')?.scrollIntoView({behavior:'smooth',block:'start'});}catch(err){toast(err.message,true);}finally{camAiBusy=false;const el=$('#cam-ai-panel');if(el)el.innerHTML=camAiPanelBody();}return;}
 if(e.target.closest('#close-dialog')){$('#detail-dialog').close();return;}
 const command=e.target.closest('[data-command]');if(command){if(busy)return;if(S.mode==='live'&&command.dataset.command!=='setAuto'&&fresh('auto')&&observed('auto')?.value===1&&!window.confirm('Thao tác này sẽ tắt Auto trên ESP32 và chuyển sang điều khiển tay. Tiếp tục?'))return;busy=true;$$('[data-command]').forEach(b=>b.disabled=true);command.classList.add('busy');command.title='Đang gửi…';toast('Đang chờ phản hồi thiết bị…');try{const c=await api('/api/commands',{method:command.dataset.command,value:command.dataset.value==='true',idempotencyKey:crypto.randomUUID()});toast(c.status==='acknowledged'?(S.mode==='demo'?'Đã cập nhật công tắc mô phỏng.':'ESP32 đã phản hồi lệnh.'):'Thiết bị phản hồi khác yêu cầu.',c.status!=='acknowledged');}catch(err){toast(err.message,true);}finally{busy=false;await refresh();}return;}
 const ack=e.target.closest('[data-ack]');if(ack){ack.disabled=true;try{await api('/api/alerts/'+encodeURIComponent(ack.dataset.ack),{});await refresh();toast('Đã xác nhận xem cảnh báo.');}catch(err){toast(err.message,true);ack.disabled=false;}return;}
 const action=e.target.closest('[data-action]');if(!action)return;const a=action.dataset.action;
 if(a==='export'){const {start,end}=nowRange();window.location.assign(`/api/export?metric=${metric}&start=${start}&end=${end}`);return;}
 if(a==='stream'){streaming=!streaming;render();return;}
 if(a==='install-app'){if(!installPrompt)return;installPrompt.prompt();const choice=await installPrompt.userChoice.catch(()=>null);if(choice?.outcome==='accepted'){installPrompt=null;$('#install-app')?.setAttribute('hidden','');toast('Đang cài ứng dụng AoTom lên màn hình chính.');}return;}
 if(a==='refresh-cam-ai'){action.disabled=true;try{await loadCameraAi();toast(camAiStatus?.available?`Dịch vụ AI sẵn sàng (${camAiStatus.detector}).`:'Dịch vụ AI chưa chạy.');}finally{action.disabled=false;}return;}
 if(a==='analyze-phone-cam'){$('#cam-ai-camera')?.click();return;}
 if(a==='analyze-upload'){
  const file=$('#cam-ai-file')?.files?.[0];
  if(!file){toast('Hãy chọn một file ảnh trước.',true);return;}
  await analyzeUploadedFile(file);
  return;
 }
 action.disabled=true;
 try{if(a==='logout'){await api('/api/logout',{});location.reload();return;}if(a==='sync'){const d=await api('/api/sync',{});if(!d.ok)throw Error(d.status?.error||'Đồng bộ thất bại.');toast('Đã đồng bộ dữ liệu.');}
 if(a==='weather'){await api('/api/weather/refresh',{});toast('Đã lấy dự báo Open-Meteo.');}
 if(a==='capture'){await api('/api/camera/capture',{});toast('Đã lưu ảnh. Chưa chạy nhận diện.');}
 if(a==='train'){await api('/api/models/train',{metric:aiMetric});toast('Đã huấn luyện và lưu phiên bản baseline.');}
 await refresh();}catch(err){toast(err.message,true);}finally{action.disabled=false;}
});
async function analyzeUploadedFile(file){
 if(!file)return;
 if(file.size>8*1024*1024){toast('Ảnh vượt quá giới hạn 8 MB.',true);return;}
 const zalo=$('#cam-ai-zalo')?.checked?'1':'0';
 camAiBusy=true;const panel=$('#cam-ai-panel');if(panel)panel.innerHTML=camAiPanelBody();
 toast('Đang chạy AI nhận diện người…');
 try{
  const q=new URLSearchParams({zalo,filename:file.name||'phone-capture.jpg'});
  const r=await fetch('/api/camera/analyze?'+q,{method:'POST',headers:{'X-App-Token':S.token,'Content-Type':file.type||'image/jpeg'},body:file});
  const d=await r.json().catch(()=>({}));
  if(!r.ok)throw Error(d.error||'Phân tích ảnh thất bại.');
  camAiResult=d;
  toast(d.count?`Phát hiện ${d.count} người (${Math.round((d.conf||0)*100)}%).`:'Không phát hiện người trong ảnh.');
  await loadCameraAi();
 }catch(err){toast(err.message,true);}finally{camAiBusy=false;const el=$('#cam-ai-panel');if(el)el.innerHTML=camAiPanelBody();}
}
document.addEventListener('change',e=>{if(e.target.id==='cam-ai-camera'){const f=e.target.files?.[0];e.target.value='';if(f)analyzeUploadedFile(f);return;}if(e.target.id==='chart-session'){chartSession=e.target.value;render();return;}if(e.target.id==='history-metric'){metric=e.target.value;historyPage=1;render();}if(e.target.id==='history-hours'){hours=+e.target.value;historyPage=1;render();}if(e.target.id==='ai-metric'){aiMetric=e.target.value;render();}});
document.addEventListener('submit',async e=>{if(e.target.id!=='settings-form')return;e.preventDefault();const f=new FormData(e.target),num=k=>Number(f.get(k)),b={pondName:f.get('pondName'),latitude:f.get('latitude')===''?null:num('latitude'),longitude:f.get('longitude')===''?null:num('longitude'),thresholds:Object.fromEntries(['tempMin','tempMax','phMin','phMax','turbMax'].map(k=>[k,num(k)])),weather:Object.fromEntries(['rainMm','windKmh','hotC'].map(k=>[k,num(k)]))};const submit=e.target.querySelector('[type=submit]');submit.disabled=true;try{await api('/api/settings',b);await refresh();toast('Đã lưu cài đặt'+(S.mode==='demo'?' trong RAM của phiên mô phỏng.':'.'));}catch(err){toast(err.message,true);submit.disabled=false;}});

document.addEventListener('input',e=>{const f=e.target.closest('#settings-form');if(!f)return;f.dataset.dirty='true';$('#dirty-note').textContent='Có thay đổi chưa lưu';e.target.setCustomValidity('');const note=e.target.parentElement.querySelector('.field-error');if(note)note.textContent='';const t=f.elements;for(const prefix of ['temp','ph']){t[prefix+'Max'].setCustomValidity(Number(t[prefix+'Max'].value)<=Number(t[prefix+'Min'].value)?'Ngưỡng trên phải lớn hơn ngưỡng dưới.':'');}const a=t.latitude,b=t.longitude;const missing=(a.value==='')!==(b.value==='');a.setCustomValidity(missing?'Nhập đủ cả vĩ độ và kinh độ.':'');b.setCustomValidity(missing?'Nhập đủ cả vĩ độ và kinh độ.':'');});
document.addEventListener('invalid',e=>{if(!e.target.closest('#settings-form'))return;let note=e.target.parentElement.querySelector('.field-error');if(!note){note=document.createElement('p');note.className='field-error';e.target.after(note);}note.textContent=e.target.validationMessage;},true);
window.addEventListener('beforeunload',e=>{if($('#settings-form')?.dataset.dirty==='true'){e.preventDefault();e.returnValue='';}});

// Màn hình nhập mã PIN (khi mở web từ điện thoại / máy khác trong cùng Wi-Fi).
function showLogin(message=''){
 if(locked&&$('#login-form'))return;
 locked=true;
 $('#app').innerHTML=`<main class="login"><div class="hero-glow" aria-hidden="true"></div><div class="hero-glow two" aria-hidden="true"></div><form class="login-card" id="login-form" autocomplete="off"><span class="brand-mark">${icon('shrimp',26)}</span><h1>AoTom Nexus</h1><p class="subtitle">Nhập mã PIN của nhóm để xem và điều khiển ao.</p><label class="field">Mã PIN<input id="pin" name="pin" type="password" inputmode="numeric" pattern="[0-9]*" minlength="6" maxlength="12" autocomplete="current-password" required></label><p class="login-error" id="login-error" role="alert">${esc(message)}</p><button class="btn primary" type="submit">${icon('lock',16)} Mở khoá</button><small>Thiết bị này giữ đăng nhập trong vài ngày. Mã PIN đặt trong file .env trên máy chạy server.</small></form></main>`;
 setTimeout(()=>$('#pin')?.focus(),60);
}
document.addEventListener('submit',async e=>{
 if(e.target.id!=='login-form')return;e.preventDefault();
 const btn=e.target.querySelector('button[type=submit]');btn.disabled=true;
 try{
  const r=await fetch('/api/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pin:$('#pin').value})});
  const d=await r.json().catch(()=>({}));
  if(!r.ok)throw Error(d.error||'Không đăng nhập được.');
  location.reload();
 }catch(err){$('#login-error').textContent=err.message;$('#pin').value='';$('#pin').focus();btn.disabled=false;$('.login-card').classList.remove('shake');void $('.login-card').offsetWidth;$('.login-card').classList.add('shake');}
});
// Giao diện sáng/tối: lưu lựa chọn trong trình duyệt (bọc try/catch vì trình duyệt có thể chặn lưu).
function setTheme(t){document.documentElement.dataset.theme=t;try{localStorage.setItem('aotom-theme',t);}catch{}const m=$('meta[name=theme-color]');if(m)m.content=t==='dark'?'#0b1411':'#f2f6f3';}
// Cuộn mượt (Lenis) chỉ bật trên máy tính có chuột và khi không bật "giảm chuyển động".
async function initSmoothScroll(){
 if(reduceMotion()||!matchMedia('(hover: hover) and (pointer: fine)').matches)return;
 try{const {default:Lenis}=await import('/vendor/lenis.mjs');lenis=new Lenis({duration:1.05,smoothWheel:true,autoRaf:true,prevent:node=>!!node.closest?.('.table-wrap,.sidebar,dialog,select')});}catch{lenis=null;}
}
window.addEventListener('scroll',()=>$('.topbar')?.classList.toggle('scrolled',window.scrollY>8),{passive:true});
window.addEventListener('resize',()=>moveIndicator(),{passive:true});
document.addEventListener('keydown',e=>{if(e.key==='Escape')$('.sidebar')?.classList.remove('open');});
window.addEventListener('beforeinstallprompt',e=>{e.preventDefault();installPrompt=e;$('#install-app')?.removeAttribute('hidden');});
window.addEventListener('appinstalled',()=>{installPrompt=null;$('#install-app')?.setAttribute('hidden','');});
if('serviceWorker' in navigator)navigator.serviceWorker.register('/sw.js').catch(()=>{});
initSmoothScroll();

readURL();window.addEventListener('popstate',()=>{if($('#settings-form')?.dataset.dirty==='true'&&!window.confirm('Bạn có thay đổi chưa lưu. Rời trang mà không lưu?')){syncURL(true);return;}readURL();render();});document.addEventListener('click',e=>{if(e.target.closest('#more-menu'))$('.sidebar').classList.toggle('open');});try{S=await api('/api/state');notifyNewSecurityAlerts(S.alerts);shell();}catch(e){if(!locked)$('#app').innerHTML=`<div class="loading"><h1>Chưa kết nối được máy chủ</h1><p>${esc(e.message)}</p><p>Chạy npm start rồi mở http://localhost:3000.</p></div>`;}
setInterval(async()=>{if(!S||busy||document.hidden||locked)return;const choosingSession=page==='overview'&&document.activeElement?.closest('#session-controls');const auto=['overview','alerts','controls'].includes(page)&&!choosingSession;await refresh(false);if(auto&&!pollFailures)await updateLive();},5000);
