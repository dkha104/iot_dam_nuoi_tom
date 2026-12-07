// Additive pH panel. Forecasting is read-only and independent of temperature.
let busy=false,last=null,message='',failed=false;
const time=d=>new Date(d).toLocaleString('vi-VN',{timeZone:'Asia/Ho_Chi_Minh'});
function paint(panel){
 const button=panel.querySelector('button'),result=panel.querySelector('[role="status"]');
 button.disabled=busy;button.textContent=busy?'Đang tính dự báo pH…':'Chạy dự báo LSTM pH';
 result.replaceChildren();
 if(message){const p=document.createElement('p');p.className=failed?'notice amber':'card-desc';p.textContent=message;result.append(p);}
 if(!last)return;
 const context=document.createElement('p');context.className='card-desc';
 context.textContent=`${last.source==='demo'?'Dữ liệu mô phỏng':'Dữ liệu đang đo'} · ${last.model} · Dữ liệu đến ${time(last.dataEnd)} · Tính lúc ${time(last.issuedAt)} (giờ Việt Nam). Bấm chạy lại để cập nhật.`;
 const wrap=document.createElement('div');wrap.className='table-wrap';
 const table=document.createElement('table');table.setAttribute('aria-label','Dự báo pH bằng LSTM');
 const head=document.createElement('thead'),row=document.createElement('tr');
 for(const label of ['THỜI HẠN','THỜI ĐIỂM DỰ BÁO','GIÁ TRỊ pH']){const th=document.createElement('th');th.scope='col';th.textContent=label;row.append(th);}head.append(row);
 const body=document.createElement('tbody');
 for(const f of last.forecasts){const tr=document.createElement('tr');for(const value of [`+${f.horizonMinutes} phút`,time(f.targetAt),f.value.toLocaleString('vi-VN',{minimumFractionDigits:2,maximumFractionDigits:2})]){const td=document.createElement('td');td.textContent=value;tr.append(td);}body.append(tr);}
 table.append(head,body);wrap.append(table);
 const warning=document.createElement('p');warning.className='notice amber';warning.textContent=last.warning;
 result.append(context,wrap,warning);
}
function mount(){
 const toolbar=document.querySelector('.ai-toolbar');if(!toolbar||document.getElementById('ph-lstm-panel'))return;
 const panel=document.createElement('section');panel.id='ph-lstm-panel';panel.className='card panel';
 const title=document.createElement('h2');title.textContent='Dự báo pH bằng LSTM · thử nghiệm';
 const note=document.createElement('p');note.className='card-desc';note.textContent='Mô hình pH đã huấn luyện · lịch sử 3 giờ (36 ô × 5 phút) · dự báo 15, 30 và 60 phút. Mỗi ô cần ít nhất 4 phút đo hợp lệ. Không nội suy dữ liệu thiếu; không cần huấn luyện lại baseline.';
 const button=document.createElement('button');button.className='btn primary';button.type='button';
 const result=document.createElement('div');result.setAttribute('role','status');result.setAttribute('aria-live','polite');
 button.addEventListener('click',async()=>{
  if(busy)return;busy=true;last=null;failed=false;message='Đang đọc lịch sử và tính dự báo pH…';paint(panel);
  try{
   const response=await fetch('/api/forecast/ph',{cache:'no-store'}),d=await response.json();
   if(!response.ok)throw Error(d.error||'Không thể dự báo pH.');
   last=d;message='';
  }catch(e){failed=true;message=e.message;}finally{busy=false;const current=document.getElementById('ph-lstm-panel');if(current)paint(current);}
 });
 panel.append(title,note,button,result);toolbar.closest('section').before(panel);paint(panel);
}
new MutationObserver(mount).observe(document.body,{childList:true,subtree:true});mount();
