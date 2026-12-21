// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import {createConnectionSettings} from './live/connection.js';
import {createCameraViews} from './live/views.js';
import {activityView, currentModelNames, displayMessage, element, renderActivity} from './live/activity.js';
import {bindTofSelection, movementAvailability, renderMetrics, staleMetrics, usesDirectControl} from './live/telemetry.js';

const $=id=>document.getElementById(id);
let token='',busy=false,posting=false,online=false,lastPoll=0;
const agentName='Hermes Agent';
let activeModels=currentModelNames();
let sceneMode=false,cameraViews,connectionSettings,connectionSwitching=false;
let pendingDelivery=null;
let refreshing=false,sceneResetting=false,chatId,pollEpoch=0;
const messageViews=new Map(),runDetails=new Map();
const newId=()=>Array.from(crypto.getRandomValues(new Uint8Array(16)),x=>x.toString(16).padStart(2,'0')).join('');
function error(message){$('chat-error').textContent=message||'';$('chat-error').hidden=!message;}
async function post(path,body,keepalive=false,signal){
  const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-Duck-Token':token},body:JSON.stringify(body),keepalive,signal});
  const data=await response.json();if(!response.ok)throw new Error(data.error||'Request failed');return data;
}
function controls(){
  const unavailable=!token||busy||posting||refreshing||connectionSwitching||!online;
  $('send').disabled=unavailable||!$('message').value.trim();
  $('refresh-chat').disabled=unavailable;
  if($('reset-demo'))$('reset-demo').disabled=!token||posting||refreshing||sceneResetting||!online;
  document.querySelectorAll('[data-prompt]').forEach(button=>{button.disabled=unavailable;});
}
function acknowledgeDelivery(request){
  request.acknowledged=true;
  if(pendingDelivery===request)pendingDelivery=null;
  if($('message').value.trim()===request.message){$('message').value='';resizeMessage();}
  if($('chat-error').textContent.startsWith('Request may have been received.'))error('');
}
function resizeMessage(){
  const field=$('message'),form=field.form,composer=form.parentElement;
  const pixels=value=>parseFloat(value)||0;
  const fieldStyle=getComputedStyle(field),minimum=pixels(fieldStyle.minHeight);
  const maximum=parseFloat(fieldStyle.maxHeight)||Infinity,scrollTop=field.scrollTop;
  // Measure the original layout with a one-line input. Growing the input must
  // not enlarge the shared composer/ToF row or take space from the camera.
  field.style.height=minimum+'px';
  const style=getComputedStyle(composer);
  let occupied=pixels(style.paddingTop)+pixels(style.paddingBottom),visible=0;
  for(const child of composer.children){
    const childStyle=getComputedStyle(child);
    if(childStyle.display==='none')continue;
    visible++;
    occupied+=pixels(childStyle.marginTop)+pixels(childStyle.marginBottom);
    occupied+=child===form
      ?pixels(childStyle.borderTopWidth)+pixels(childStyle.borderBottomWidth)+pixels(childStyle.paddingTop)+pixels(childStyle.paddingBottom)
      :child.getBoundingClientRect().height;
  }
  occupied+=Math.max(0,visible-1)*pixels(style.rowGap);
  const innerHeight=composer.getBoundingClientRect().height-pixels(style.borderTopWidth)-pixels(style.borderBottomWidth);
  const limit=Math.max(minimum,Math.min(maximum,Math.floor(innerHeight-occupied)));
  field.style.height=Math.min(field.scrollHeight,limit)+'px';
  field.scrollTop=scrollTop;
}
async function loadRunDetails(view){
  const key=view.message.id.match(/^([a-f0-9]{32})a$/)?.[1];
  if(!key||view.loading||['thinking','executing','awaiting_confirmation','awaiting_approval'].includes(view.message.status))return;
  if(runDetails.has(key)){view.run=runDetails.get(key);renderActivity(view, agentName, activeModels);return;}
  view.loading=true;view.detailError='';renderActivity(view, agentName, activeModels);
  try{
    const response=await fetch('/api/runs/'+key,{cache:'no-store'});
    if(!response.ok)throw new Error('Recorded details unavailable');
    const run=await response.json();
    if(['thinking','executing','awaiting_confirmation','awaiting_approval'].includes(run.status))return;
    runDetails.set(key,run);view.run=run;
  }catch(e){view.detailError='Additional run details are unavailable. The saved call and response are shown above.';}
  finally{view.loading=false;renderActivity(view, agentName, activeModels);}
}
function addMessage(message,run=null){
  let view=messageViews.get(message.id);
  if(!view){
    const author=message.role==='user'?'YOU':agentName.toUpperCase();
    const article=element('article'),label=element('div','message-author',author),p=element('p');
    article.dataset.messageId=message.id;article.append(label,p);$('messages').append(article);
    view={article,p};messageViews.set(message.id,view);
  }
  const signature=JSON.stringify([message,run,activeModels]);if(view.signature===signature)return;
  view.signature=signature;view.message=message;
  view.run=run||{...view.run,status:message.status,response:message.text,result:message.result};
  const display=displayMessage(message, agentName);
  view.article.className='message '+message.role+' '+(display.blocked?'blocked':message.status||'');
  view.p.textContent=display.text;
  const savedReply=/^[a-f0-9]{32}a$/.test(message.id);
  if(message.role==='assistant'&&(savedReply||view.activity||message.tool||run||['failed','cancelled','interrupted','awaiting_confirmation','awaiting_approval'].includes(message.status))){
    if(!view.activity)activityView(view, loadRunDetails);
    renderActivity(view, agentName, activeModels);
    if(view.activity.details.open)loadRunDetails(view);
  }
  return view;
}
function clearChatView(){
  for(const view of messageViews.values())view.article.remove();
  messageViews.clear();runDetails.clear();
  $('messages').scrollTop=0;
}
function beginFreshChat(id){
  chatId=id;
  clearChatView();
  pendingDelivery=null;
  $('message').value='';
  resizeMessage();
}

export function render(data){
  activeModels=currentModelNames(data);
  document.title=`Microduck · ${agentName}`;
  if(chatId!==data.chat_id){clearChatView();chatId=data.chat_id;}
  sceneResetting=!!data.resetting_scene;
  $('reset-demo').hidden=!data.can_reset_scene;
  $('reset-status').hidden=!sceneResetting;
  if(sceneResetting)$('reset-status').textContent='Resetting the scene and chat…';
  token=data.csrf_token;online=true;lastPoll=Date.now();busy=!!data.active||sceneResetting;
  if(pendingDelivery&&(data.active?.id===pendingDelivery.id||(data.messages||[]).some(message=>
    message.id===pendingDelivery.id+'u'||message.id===pendingDelivery.id+'a')))acknowledgeDelivery(pendingDelivery);
  const robot=data.robot;
  cameraViews?.update(data.connection);
  connectionSettings?.update(data);
  const directControl=usesDirectControl(robot);
  document.querySelector('.studio').classList.toggle('direct-control',directControl);
  window.DuckCamera?.update(robot,token,{visible:!sceneMode});
  const viewer=window.DuckCamera?.status(),backendCamera=robot.camera_transport==='backend_webrtc';
  const live=backendCamera?viewer?.live===true:robot.camera_live;
  renderMetrics(data, agentName);
  const views=$('saved-viewpoints'),choices=(robot.viewpoints?.views||[]).filter(v=>v.ready);
  if(views&&views.dataset.choices!==JSON.stringify(choices)){
    views.dataset.choices=JSON.stringify(choices);views.replaceChildren();
    for(const view of choices){
      const button=element('button','',`Inspect · ${view.name}`);button.type='button';button.dataset.motion='';
      button.addEventListener('click',()=>{$('message').value=`Inspect the scene using the saved viewpoint ${JSON.stringify(view.name)}.`;resizeMessage();$('message').focus();controls();});
      views.append(button);
    }
    views.hidden=!choices.length;
  }
  if(views&&directControl)views.hidden=true;
  const movement=movementAvailability(robot, agentName);
  $('movement-notice').hidden=!robot.connected||!movement.blocked;
  if(movement.blocked){$('movement-notice-title').textContent=movement.title;$('movement-notice-detail').textContent=movement.detail;}
  document.querySelectorAll('[data-motion]').forEach(button=>{
    button.disabled=busy||posting||!online;
    button.title=`Ask ${agentName}: `+button.dataset.prompt;
  });
  document.querySelector('.camera').classList.toggle('offline',!live&&!sceneMode);
  const testVideo=backendCamera?viewer?.live&&viewer.signal==='test_pattern':robot.video_live&&robot.camera_signal==='test_pattern';
  $('live-badge').hidden=sceneMode;
  $('live-badge').classList.toggle('online',live);$('live-label').textContent=testVideo?'TEST VIDEO':live?'STREAMING':'OFFLINE';
  $('live-badge').title=live?'Video is arriving. The standard API does not verify whether its source is a physical camera.':'';
  $('camera-empty').hidden=sceneMode||live;
  $('camera-empty').querySelector('h2').textContent=testVideo?'Test video detected':robot.connected?'Waiting for camera frames':'Connecting to your duck';
  $('camera-empty').querySelector('p').textContent=testVideo?'The dashboard is receiving test video rather than a camera view.':viewer?.error||(robot.connected?'The camera stream has paused.':'Check that MicroDuck is powered on and connected to Wi-Fi.');
  const action=data.active?.action?.action||data.active?.action_attempts?.at(-1)?.action||data.active?.selected_action?.action;
  const actionText=data.active?.stage==='cosmos'?`${activeModels.vlm} is looking…`:{stand:'Standing up…',sit:'Sitting down…',status:'Checking the duck…',stop:'Stopping…'}[action]||'Running your request…';
  const startup=data.models?.startup?.state,plannerReady=startup==='ready'||(startup!=='failed'&&data.models?.planner?.ready);
  const idleText=plannerReady?'':startup==='failed'?`${agentName} unavailable`:`${agentName} is starting…`;
  $('agent-status').textContent=data.active?.status==='executing'?actionText:busy?`${agentName} is thinking…`:idleText;
  document.querySelector('.chat-state').hidden=!busy&&!!plannerReady;
  $('agent-dot').classList.toggle('online',!busy&&!!plannerReady);
  const log=$('messages'),nearBottom=log.scrollHeight-log.scrollTop-log.clientHeight<120;
  data.messages.forEach(message=>addMessage(message));
  if(data.active){
    const run=data.active;
    addMessage({id:run.id+'a',role:'assistant',status:run.status,tool:run.hermes?.decision,
      text:run.status==='executing'?(run.stage==='cosmos'?`${activeModels.vlm} is analyzing the scene…`:'The controller is handling your request…'):run.result?`${agentName} is preparing your answer…`:`${agentName} is choosing the right tool…`},run);
  }
  if(nearBottom)log.scrollTop=log.scrollHeight;
  controls();
}
let polling=false;
export async function poll(){
  if(polling)return;polling=true;
  const epoch=pollEpoch;
  try{const response=await fetch('/api/status',{cache:'no-store'});if(!response.ok)throw new Error('Dashboard unavailable');const data=await response.json();if(epoch===pollEpoch&&!refreshing)render(data);}
  catch(e){if(epoch===pollEpoch&&!refreshing){online=false;document.querySelector('.chat-state').hidden=false;$('agent-status').textContent=`${agentName} connection lost`;$('agent-dot').classList.remove('online');staleMetrics();cameraViews?.disconnect();connectionSettings?.disconnected();window.DuckCamera?.update({},'');controls();}}
  finally{polling=false;}
}
export async function submit(event){
  event?.preventDefault();if(busy||posting||refreshing||connectionSwitching||!token||!online)return;
  const message=$('message').value.trim();if(!message)return;
  if(new TextEncoder().encode(message).length>500){error('Please keep your message under 500 bytes.');return;}
  const request=pendingDelivery?.message===message?pendingDelivery:{id:newId(),message};
  pendingDelivery=request;
  posting=true;controls();error('');
  try{await post('/api/chat',{request_id:request.id,message});acknowledgeDelivery(request);await poll();$('messages').scrollTop=$('messages').scrollHeight;}
  catch(e){if(!request.acknowledged)error('Request may have been received. Check status before sending another command. '+(e.message||''));}
  finally{posting=false;controls();$('message').focus();}
}
async function refreshChat(){
  if(busy||posting||refreshing||connectionSwitching||!token||!online)return;
  refreshing=true;pollEpoch++;controls();error('');
  try{
    const result=await post('/api/chat/reset',{});
    beginFreshChat(result.chat_id);
  }catch(e){error('Chat could not be refreshed. '+e.message);}
  finally{refreshing=false;pollEpoch++;controls();await poll();$('message').focus();}
}
export async function stop(){
  error('');$('stop').textContent='Stopping…';
  try{await post('/api/stop',{});await poll();}
  catch(e){error('Stop was not verified. '+e.message);}
  finally{$('stop').textContent='■ Stop';}
}
function applyTheme(theme){
  const dark=theme==='dark';
  document.documentElement.dataset.theme=dark?'dark':'light';
  document.querySelector('meta[name="theme-color"]').content=dark?'#0b0e11':'#ffffff';
  $('dashboard-theme').value=dark?'dark':'light';
}

function startDashboard() {
  bindTofSelection();
  cameraViews=createCameraViews({post:(path,body)=>post(path,body,false,AbortSignal.timeout(8000)),
    onChange:state=>{sceneMode=state.usesImage;}});
  connectionSettings=createConnectionSettings({
    getState:()=>({posting,refreshing}), post:(path,body)=>post(path,body,false,AbortSignal.timeout(30000)),
    onSwitching:value=>{connectionSwitching=value;controls();},
  });
  setInterval(()=>cameraViews.refresh(),100);
  let savedTheme;
  try{savedTheme=localStorage.getItem('microduck-theme');}catch{}
  applyTheme(savedTheme);
  $('dashboard-theme').addEventListener('change',event=>{
    applyTheme(event.target.value);
    try{localStorage.setItem('microduck-theme',event.target.value);}catch{}
  });
  $('chat-form').addEventListener('submit',submit);
  $('message').addEventListener('input',()=>{resizeMessage();controls();});
  $('message').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();submit();}});
  $('stop').addEventListener('click',stop);
  $('refresh-chat').addEventListener('click',refreshChat);
  $('reset-demo')?.addEventListener('click',async()=>{
    $('demo-options').open=false;
    if(!token||!online||posting||refreshing||sceneResetting)return;
    if(!window.confirm(`Reset the simulated scene and start a fresh ${agentName} chat? This stops the current task. Saved run logs are kept.`))return;
    refreshing=true;pollEpoch++;controls();error('');
    $('reset-status').hidden=false;$('reset-status').textContent='Resetting the scene and chat…';
    try{
      const result=await post('/api/sim/reset',{chat_id:chatId});
      beginFreshChat(result.chat_id);
      await poll();
      await cameraViews.reload();
    }catch(e){error('Reset could not be verified. '+e.message);}
    finally{refreshing=false;pollEpoch++;$('reset-status').hidden=true;controls();await poll();}
  });
  document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!connectionSettings?.isOpen){e.preventDefault();stop();}});
  document.querySelectorAll('[data-prompt]').forEach(button=>button.addEventListener('click',()=>{$('message').value=button.dataset.prompt;resizeMessage();$('message').focus();controls();}));
  $('fit-view').addEventListener('click',()=>{const fill=document.querySelector('.camera').classList.toggle('fill');$('fit-view').setAttribute('aria-label',fill?'Show full camera view':'Fill camera view');$('fit-view').title=fill?'Show the entire camera image':'Fill screen (crops the image)';window.DuckCamera?.layout();});
  window.addEventListener('pagehide',()=>{if((busy||posting)&&token)post('/api/stop',{},true).catch(()=>{});});
  setInterval(()=>{if(Date.now()-lastPoll>2500){online=false;document.querySelector('.chat-state').hidden=false;$('agent-status').textContent=`Connecting to ${agentName}…`;$('agent-dot').classList.remove('online');document.querySelector('.camera').classList.add('offline');$('camera-empty').hidden=sceneMode;$('live-label').textContent='OFFLINE';$('live-badge').classList.remove('online');staleMetrics();cameraViews?.disconnect();connectionSettings?.disconnected();window.DuckCamera?.update({},'');controls();}},1000);
  window.addEventListener('resize',resizeMessage);
  if(window.ResizeObserver)new ResizeObserver(resizeMessage).observe($('message').form.parentElement);
  resizeMessage();controls();poll();setInterval(()=>{if(!document.hidden||Date.now()-lastPoll>1000)poll();},200);
}

document.addEventListener('DOMContentLoaded', startDashboard);
