// Additive forecast panel: preserve the existing baseline workflow and design.
function mount(){
  const toolbar=document.querySelector('.ai-toolbar');if(!toolbar||document.getElementById('lstm-panel'))return;
  const panel=document.createElement('section');panel.id='lstm-panel';panel.className='card panel';
  const title=document.createElement('h2');title.textContent='Dự báo nhiệt độ bằng LSTM · thử nghiệm';
  const note=document.createElement('p');note.className='card-desc';note.textContent='Dùng lịch sử 180 phút để ước tính trước 15, 30 và 60 phút. Cần đủ 181 điểm đo theo phút liên tục vừa hoàn tất. Không tự điều khiển bơm/quạt.';
  const button=document.createElement('button');button.className='btn primary';button.textContent='Chạy dự báo LSTM';
  const result=document.createElement('div');result.setAttribute('role','status');result.setAttribute('aria-live','polite');
  button.addEventListener('click',async()=>{
    button.disabled=true;result.textContent='Đang tính dự báo…';
    try{const response=await fetch('/api/forecast/temp',{cache:'no-store'});const d=await response.json();if(!response.ok)throw Error(d.error||'Không thể dự báo.');
      result.replaceChildren();const context=document.createElement('p');context.textContent=`${d.source==='demo'?'Dữ liệu mô phỏng':'Dữ liệu đang đo'} · dữ liệu đến ${new Date(d.dataEnd).toLocaleString('vi-VN')} · ${d.model}`;result.append(context);
      const list=document.createElement('ul');for(const f of d.forecasts){const li=document.createElement('li');li.textContent=`+${f.horizonMinutes} phút (${new Date(f.targetAt).toLocaleTimeString('vi-VN')}): ${f.value.toFixed(2)} °C`;list.append(li);}result.append(list);
      const warning=document.createElement('p');warning.className='card-desc';warning.textContent=d.warning;result.append(warning);
    }catch(e){result.textContent=e.message;}finally{button.disabled=false;}
  });
  panel.append(title,note,button,result);toolbar.closest('section').after(panel);
}
new MutationObserver(mount).observe(document.body,{childList:true,subtree:true});mount();
