import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {unlink} from 'node:fs/promises';
test('camera adapter saves actual bytes and proxies MJPEG without aborting a completed GET request',async()=>{
 const png=Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aLGQAAAAASUVORK5CYII=','base64');
 const camera=http.createServer((req,res)=>{if(req.url==='/capture'){res.writeHead(200,{'Content-Type':'image/png'});res.end(png);return;}res.writeHead(200,{'Content-Type':'multipart/x-mixed-replace; boundary=frame'});res.write('--frame\r\nContent-Type: image/png\r\n\r\n');res.write(png);setTimeout(()=>res.end('\r\n--frame--'),80);});
 await new Promise(r=>camera.listen(0,'127.0.0.1',r));const cameraBase=`http://127.0.0.1:${camera.address().port}`;
 const child=spawn(process.execPath,['src/server.js','--port','3198'],{env:{...process.env,APP_MODE:'demo',CAMERA_CAPTURE_URL:cameraBase+'/capture',CAMERA_STREAM_URL:cameraBase+'/stream'},stdio:['ignore','pipe','pipe']});
 let media;
 try{await new Promise((resolve,reject)=>{const t=setTimeout(()=>reject(Error('Startup timeout')),10000);child.stdout.on('data',x=>{if(String(x).includes('http://localhost:3198')){clearTimeout(t);resolve();}});});
 const base='http://127.0.0.1:3198',state=await(await fetch(base+'/api/state')).json();assert.equal(state.connection.camera,true);
 const r=await fetch(base+'/api/camera/capture',{method:'POST',headers:{'X-App-Token':state.token,'Content-Type':'application/json'},body:'{}'});assert.equal(r.status,201);media=await r.json();assert.equal(media.sizeBytes,png.length);assert.equal(media.inferenceStatus,'not_run');
 const saved=Buffer.from(await(await fetch(base+'/api/media/'+media._id)).arrayBuffer());assert.deepEqual(saved,png);
 const stream=await fetch(base+'/api/camera/stream',{signal:AbortSignal.timeout(3000)});assert.equal(stream.status,200);const bytes=Buffer.from(await stream.arrayBuffer());assert.ok(bytes.includes(png));assert.match(stream.headers.get('content-type'),/multipart/);
 }finally{child.kill('SIGTERM');await once(child,'exit');camera.closeAllConnections();await new Promise(r=>camera.close(r));if(media)await unlink(new URL('../data/images/'+media.storageKey,import.meta.url));}
});

test('camera AI proxy supports demo image uploads and captured ESP32-CAM media analysis',async()=>{
 const png=Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aLGQAAAAASUVORK5CYII=','base64');
 const camera=http.createServer((req,res)=>{res.writeHead(200,{'Content-Type':'image/png'});res.end(png);});
 const aiMock=http.createServer((req,res)=>{
  if(req.url.startsWith('/api/status')){res.writeHead(200,{'Content-Type':'application/json'});res.end(JSON.stringify({ok:true,detector:'MockYOLO',zaloConfigured:false,autoMonitor:false,online:false,person:false,count:0,conf:0,frames:0,alerts:[]}));return;}
  if(req.url.startsWith('/api/analyze')){
   const chunks=[];req.on('data',c=>chunks.push(c));req.on('end',()=>{
    const body=Buffer.concat(chunks);assert.ok(body.length>0);
    res.writeHead(200,{'Content-Type':'application/json'});
    res.end(JSON.stringify({person:true,count:1,conf:0.91,boxes:[{label:'person',x1:1,y1:1,x2:10,y2:10,conf:0.91}],detector:'MockYOLO',ms:12,zaloConfigured:false,zaloQueued:false,image:'data:image/png;base64,'+png.toString('base64')}));
   });return;
  }
  res.writeHead(404);res.end();
 });
 await new Promise(r=>camera.listen(0,'127.0.0.1',r));
 await new Promise(r=>aiMock.listen(0,'127.0.0.1',r));
 const cameraBase=`http://127.0.0.1:${camera.address().port}`;
 const aiBase=`http://127.0.0.1:${aiMock.address().port}`;
 const child=spawn(process.execPath,['src/server.js','--port','3192'],{env:{...process.env,APP_MODE:'demo',CAMERA_CAPTURE_URL:cameraBase+'/capture',AI_SERVICE_URL:aiBase},stdio:['ignore','pipe','pipe']});
 let media;
 try{
  await new Promise((resolve,reject)=>{const t=setTimeout(()=>reject(Error('Startup timeout')),10000);child.stdout.on('data',x=>{if(String(x).includes('http://localhost:3192')){clearTimeout(t);resolve();}});});
  const base='http://127.0.0.1:3192',state=await(await fetch(base+'/api/state')).json();
  const status=await(await fetch(base+'/api/camera/ai/status')).json();
  assert.equal(status.available,true);assert.equal(status.detector,'MockYOLO');
  const upRes=await fetch(base+'/api/camera/analyze?filename=test.png',{method:'POST',headers:{'X-App-Token':state.token,'Content-Type':'image/png'},body:png});
  assert.equal(upRes.status,200);const up=await upRes.json();
  assert.equal(up.count,1);assert.equal(up.source,'upload');assert.equal(up.detector,'MockYOLO');
  const capRes=await fetch(base+'/api/camera/capture',{method:'POST',headers:{'X-App-Token':state.token,'Content-Type':'application/json'},body:'{}'});
  assert.equal(capRes.status,201);media=await capRes.json();
  const camRes=await fetch(base+'/api/camera/analyze',{method:'POST',headers:{'X-App-Token':state.token,'Content-Type':'application/json'},body:JSON.stringify({mediaId:media._id})});
  assert.equal(camRes.status,200);const cam=await camRes.json();
  assert.equal(cam.count,1);assert.equal(cam.source,'camera');assert.equal(cam.mediaId,media._id);
  const after=await(await fetch(base+'/api/state')).json();
  const updatedMedia=after.media.find(x=>x._id===media._id);
  assert.equal(updatedMedia.inferenceStatus,'completed');assert.equal(updatedMedia.detectedCount,1);
  assert.ok(after.alerts.some(a=>a.source==='camera-ai'&&a.kind==='security'));
 }finally{
  child.kill('SIGTERM');await once(child,'exit');
  camera.closeAllConnections();aiMock.closeAllConnections();
  await new Promise(r=>camera.close(r));await new Promise(r=>aiMock.close(r));
  if(media)await unlink(new URL('../data/images/'+media.storageKey,import.meta.url));
 }
});
