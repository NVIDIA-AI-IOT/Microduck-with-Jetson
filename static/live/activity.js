// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const modelName = value => typeof value==='string'&&value.trim()?value.trim():null;

export function currentModelNames(data={}){
  return {
    llm:modelName(data.model_roles?.llm?.model)||modelName(data.model)||'Language model',
    vlm:modelName(data.model_roles?.vlm?.model)||modelName(data.models?.cosmos?.model)||'Vision model',
  };
}

export function activityModelNames(view, current={}){
  const run=view.run||{},message=view.message||{};
  const roles=run.model_roles||message.model_roles;
  const events=run.tool_events||[];
  const inspecting=events.findLast(event=>event.name==='inspect_scene');
  const detailed=run.result||message.result;
  const result=inspecting?.result||(!inspecting?detailed:null);
  // Older tool summaries omitted the model name. Use the detailed record only
  // when its answer matches the final inspection, not an earlier tool's output.
  const matchingDetail=inspecting && inspecting===events.at(-1) && result?.ok!==false && !result?.error &&
    typeof result?.answer==='string' && result.answer===detailed?.answer;
  const working=['thinking','executing'].includes(message.status);
  // A saved response keeps the model recorded for that request. Never label an
  // older response with a different model merely because it is active today.
  return {
    llm:modelName(roles?.llm?.model)||(working&&modelName(current.llm))||'Language model',
    vlm:modelName(result?.model)||(matchingDetail&&modelName(detailed?.model))||modelName(roles?.vlm?.model)||(working&&modelName(current.vlm))||'Vision model',
  };
}

export function displayMessage(message, agentName){
  const text=message.text||'',diagnostic=message.error||text;
  if(['awaiting_confirmation','awaiting_approval'].includes(message.status))
    return {text:'This earlier request did not run. Send a new command to act.',blocked:false};
  if(message.status==='failed'&&(diagnostic.includes('Robot is too warm')||diagnostic.includes('Robot is thermally throttled')))
    return {text:'I’m a bit warm. I need to cool down.',blocked:true};
  if(message.status==='failed'&&diagnostic.includes('Another control request changed movement'))
    return {text:'I had to pause. Is someone else driving?',blocked:false};
  if(message.status==='failed'&&diagnostic.includes('Gamepad took control'))
    return {text:'The gamepad’s in charge. I’ll wait!',blocked:false};
  if(message.status==='failed')return {text:text.split('\n')[0].replace(/^Page\.evaluate:\s*(?:Error:\s*)?/,''),blocked:false};
  return {text,blocked:false};
}
export function element(tag,className='',text=''){
  const node=document.createElement(tag);node.className=className;node.textContent=text;return node;
}
function rawDetails(title){
  const details=element('details','activity-raw'),pre=element('pre');
  details.append(element('summary','',title),pre);return {details,pre};
}
function showRecordedValue(section,value){
  section.details.hidden=!value;
  if(value)section.pre.textContent=JSON.stringify(value,null,2);
}
export function activityView(view, loadRunDetails){
  const details=element('details','activity'),summary=element('summary','activity-summary');
  const heading=element('span','','Tool activity'),badge=element('span','activity-badge');summary.append(heading,badge);
  const body=element('div','activity-body'),started=element('div','activity-started');
  const source=element('div','activity-started');
  const stages=element('ol','activity-stages');
  const planner=element('li'),controller=element('li');stages.append(planner,controller);
  const tool=element('section','activity-tool'),code=element('pre');tool.append(element('h3','','Tool call'),code);
  const argumentsUsed=rawDetails('Controller arguments');
  const modelCall=rawDetails('Original model tool call');
  const result=rawDetails('Tool result');
  const timing=rawDetails('Timing');
  const failure=rawDetails('Error details');
  const note=element('div','activity-note');
  body.append(started,source,stages,tool,argumentsUsed.details,modelCall.details,result.details,timing.details,failure.details,note);
  details.append(summary,body);view.article.append(details);
  view.activity={details,badge,started,source,planner,controller,tool,code,argumentsUsed,modelCall,result,timing,failure,note};
  details.addEventListener('toggle',()=>{if(details.open)loadRunDetails(view);});
}
export function renderActivity(view, agentName, currentModels={}){
  if(!view.activity)return;
  const a=view.activity,run=view.run||{},message=view.message;
  const models=activityModelNames(view,currentModels);
  const agentSource=models.llm==='Language model'?agentName:`${agentName} · ${models.llm}`;
  const events=run.tool_events||[];
  const tool=events.at(-1)||run.hermes?.decision||message.tool;
  const inspection=tool?.name==='inspect_scene';
  const result=events.length?events:run.result||message.result;
  const status=message.status,notRun=['awaiting_confirmation','awaiting_approval'].includes(status),working=['thinking','executing'].includes(status),display=displayMessage(message, agentName);
  const failed=['failed','cancelled','interrupted'].includes(status);
  const state=notRun?'Not run':working?(status==='thinking'?`${agentName} reasoning`:'Running tool'):display.blocked?'Blocked':status==='complete'?'Complete':status==='cancelled'?'Cancelled':'Failed';
  a.badge.textContent=state;a.badge.dataset.state=working?'working':display.blocked?'blocked':failed?'failed':'complete';
  a.started.hidden=!run.created_at;
  if(run.created_at)a.started.textContent='Started '+new Date(run.created_at*1000).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit',second:'2-digit'});
  let replySource='';
  if(!working){
    if(run.reply_source==='model')replySource=`${agentSource} · based on recorded results`;
    else if(run.reply_source==='controller' || failed || notRun)replySource='Controller';
    else if(run.action_results?.length)replySource=run.hermes?'Combined tool results':'Controller';
    else if(run.hermes?.ok && run.hermes.response===run.response)replySource=agentSource;
  }
  a.source.hidden=!replySource;
  a.source.textContent=replySource?`Reply source · ${replySource}`:'';
  const plannerTitle=tool?`${agentName} tool activity`:working?`${agentName} is reasoning`:`${agentName} replied`;
  const plannerDetail=tool?`${models.llm} returned the call shown below.`:working?`Waiting for ${models.llm}.`:`${models.llm} replied without a tool call.`;
  a.planner.replaceChildren(element('strong','',plannerTitle),element('span','',plannerDetail));
  a.planner.dataset.state=working?'working':failed?'failed':'done';
  let controllerTitle,controllerDetail,controllerFailed=failed;
  if(notRun){
    controllerTitle='Request not run';controllerDetail=display.text;
  }else if(status==='thinking'){
    controllerTitle=events.length?'Tool results received':'Controller waiting';controllerDetail=events.length?`${agentName} is reading the recorded results before responding.`:'No robot action has been sent for this request.';
  }else if(status==='executing'){
    controllerTitle=inspection?`${models.vlm} is inspecting the scene`:tool?.arguments?.action==='status'?'Reading robot status':'Controller running';
    controllerDetail=inspection?'Analyzing the scene to answer your question.':tool?.arguments?.action==='status'?'Waiting for the duck’s health and posture response.':'Checking live conditions and carrying out this call. Completion is not yet confirmed.';
    if(tool?.name==='play_sound'){controllerTitle='Playing a sound';controllerDetail='Sending one short chirp; no movement requested.';}
  }else{
    controllerTitle=display.blocked?'Movement blocked':failed?(status==='cancelled'?'Request cancelled':'Request failed'):
      inspection?`${models.vlm} answered`:tool && tool.name!=='reply'?'Controller finished':'No tool used';
    const recordedSteps=run.action_results?.map(step=>step.response).filter(Boolean);
    controllerDetail=recordedSteps?.length?recordedSteps.join(' '):display.text;
    if(inspection && !failed && !display.blocked){
      const visionResult=events.length?tool.result:run.result||message.result;
      if(visionResult?.ok===false || visionResult?.error){
        controllerFailed=true;
        controllerTitle='Vision inspection failed';
        controllerDetail=visionResult.error||'The vision tool did not return a successful answer.';
      }else if(typeof visionResult?.answer==='string' && visionResult.answer.trim()){
        controllerDetail=visionResult.answer;
      }else{
        controllerTitle='Vision tool finished';
        controllerDetail='No raw vision answer was recorded for this call.';
      }
    }
  }
  a.controller.replaceChildren(element('strong','',controllerTitle),element('span','',controllerDetail));
  a.controller.dataset.state=notRun||status==='thinking'?'waiting':working?'working':controllerFailed?'failed':'done';
  a.tool.hidden=!tool;
  if(tool)a.code.textContent=(events.length?events:[tool])
    .map(call=>call.name+'('+JSON.stringify(call.arguments,null,2)+')').join('\n\n');
  const action=run.action||run.selected_action;
  const {control,...argumentsUsed}=action||{};
  showRecordedValue(a.argumentsUsed,action&&argumentsUsed);
  const calls=run.hermes?.model_tool_calls;
  showRecordedValue(a.modelCall,calls?.length&&calls);
  showRecordedValue(a.result,result);
  showRecordedValue(a.timing,run.timings&&{
    seconds:run.timings,planner:run.hermes?.planner_metrics,model:run.hermes?.worker_metrics,
  });
  a.failure.details.hidden=!failed;
  if(failed)a.failure.pre.textContent=run.error||message.error||message.text||'No error details were recorded.';
  a.note.textContent=view.loading?'Loading recorded details…':view.detailError||'';
  a.note.hidden=!a.note.textContent;
}
