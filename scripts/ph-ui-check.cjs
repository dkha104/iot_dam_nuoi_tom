// Demo server and intercepted fixtures only. Retain screenshots and all artifacts.
const {chromium}=require('playwright');
const {spawn}=require('node:child_process');
const fs=require('node:fs');
const assert=require('node:assert/strict');
(async()=>{
 const port=3203,base=`http://127.0.0.1:${port}`;
 const child=spawn(process.execPath,['src/server.js','--port',String(port)],{env:{...process.env,APP_MODE:'demo',MONGODB_URI:'',TB_URL:'',TB_USERNAME:'',TB_PASSWORD:'',CAMERA_CAPTURE_URL:'',CAMERA_STREAM_URL:'',APP_PIN:'',PIN_ON_LOCALHOST:'',HOST:'127.0.0.1'},stdio:['ignore','pipe','pipe']});
 let browser;
 try{
  await new Promise((resolve,reject)=>{const timer=setTimeout(()=>reject(Error('Demo startup timeout')),10000);child.stdout.on('data',b=>{if(String(b).includes(`http://localhost:${port}`)){clearTimeout(timer);resolve();}});child.on('error',reject);});
  // Existing demo seed has only one sample per five minutes: it must not pass coverage checks.
  const response=await fetch(base+'/api/forecast/ph');assert.equal(response.status,409);assert.match((await response.json()).error,/36/);
  const {createPhForecastService}=await import('../src/ph-forecast.js');const now=Date.now();
  const rows=Array.from({length:185},(_,i)=>({observedAt:new Date(Math.floor(now/300000)*300000-(185-i)*60000+5000),value:8,quality:'valid'}));
  const real={...await createPhForecastService({history:async()=>rows})(now),source:'demo'};assert.equal(real.metric,'ph');
  browser=await chromium.launch({headless:true,channel:'msedge'});
  const context=await browser.newContext({serviceWorkers:'block'}),page=await context.newPage();const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.route('**/*',r=>new URL(r.request().url()).origin===base?r.continue():r.abort());
  await page.route('**/api/forecast/ph',r=>r.fulfill({json:real}));
  await page.goto(base);await page.locator('.nav [data-nav="ai"]').click();
  const panel=page.locator('#ph-lstm-panel');await panel.waitFor({timeout:3000});
  await panel.getByRole('button').click();await panel.getByRole('table').waitFor();
  assert.match(await panel.innerText(),/Dữ liệu mô phỏng/);assert.equal(await panel.locator('tbody tr').count(),3);
  assert.equal(await page.locator('#lstm-panel').count(),1);
  await page.waitForTimeout(5500);assert.equal(await panel.locator('tbody tr').count(),3);
  const out=`docs/ui-review/ph-${Date.now()}`;fs.mkdirSync(out,{recursive:true});
  for(const width of [1440,390]){await page.setViewportSize({width,height:1000});assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));await page.screenshot({path:`${out}/ph-${width}.png`,fullPage:true});}
  await page.route('**/api/forecast/ph',r=>r.fulfill({status:409,json:{error:'Cần đủ 36 ô pH 5 phút liên tục'}}));
  await panel.getByRole('button').click();await page.getByText('Cần đủ 36 ô pH 5 phút liên tục',{exact:true}).waitFor();assert.equal(await panel.locator('table').count(),0);
  await page.route('**/api/forecast/ph',async r=>{await new Promise(resolve=>setTimeout(resolve,300));return r.fulfill({json:real});});
  await panel.getByRole('button').click();assert.equal(await panel.getByRole('button').isDisabled(),true);await panel.getByRole('table').waitFor();
  await page.setViewportSize({width:1440,height:1000});
  await page.locator('.nav [data-nav="overview"]').click();await page.locator('.nav [data-nav="ai"]').click();assert.equal(await panel.locator('tbody tr').count(),3);
  assert.deepEqual(errors,[]);console.log(`PH UI PASS: real demo API, results, errors, loading, rerenders, navigation, desktop/mobile. Screenshots: ${out}`);
 }finally{await browser?.close();child.kill('SIGTERM');}
})().catch(e=>{console.error(e);process.exitCode=1;});
