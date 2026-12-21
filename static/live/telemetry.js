// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const $ = id => document.getElementById(id);

function metric(id,value,state=''){
  $(id).textContent=value;$(id).dataset.state=state;
}
function optionalMetric(id,available,value,state=''){
  metric(id,available?value:'—',available?state:'');
  $(id+'-metric').hidden=!available;
}
function reading(value,suffix='',digits=0){return Number.isFinite(value)?value.toFixed(digits)+suffix:'—';}
let tofSelection=null;

function inspectTofZone(index){
  const cells=$('tof-grid').children, cell=cells[index];
  if(!cell)return;
  if(tofSelection!==null && cells[tofSelection])delete cells[tofSelection].dataset.selected;
  tofSelection=index;
  cell.dataset.selected='true';
  const detail=$('tof-zone-readout');
  detail.hidden=false;
  if(detail.textContent!==cell.title)detail.textContent=cell.title;
}

export function renderTof(tof, simulationBrake=false){
  const panel=$('tof-panel'), grid=$('tof-grid'), forward=$('tof-forward');
  // The server sends the brake corridor that the direct peer enforces.
  const brake=simulationBrake ? tof?.forward_brake : null;
  panel.hidden=!tof;
  const available=tof?.available===true && tof.rows===8 && tof.cols===8 &&
    Array.isArray(tof.zones) && tof.zones.length===64;
  grid.hidden=!available;
  $('tof-legend').hidden=!available;
  $('tof-zone-readout').hidden=!available || tofSelection===null;
  $('tof-status').hidden=available || !tof;
  forward.hidden=!available || !brake;
  grid.dataset.forward=String(available && !!brake);
  delete forward.dataset.range;
  if(!available){
    grid.replaceChildren();
    $('tof-nearest').textContent='';
    $('tof-status').textContent=tof ? tof.error||'Distance readings unavailable.' : '';
    $('tof-zone-readout').textContent='';
    grid.title='';
    return;
  }

  // Without a brake, colour zones with the same 20 cm close band.
  const stopCm=brake ? brake.stop_distance_m*100 : 20;
  let validCount=0, noTarget=0, invalidCount=0;
  let nearestCm=Infinity, forwardCm=Infinity;
  if(grid.children.length!==64){
    grid.replaceChildren(...tof.zones.map((_,index)=>{
      const cell=document.createElement('span');
      cell.className='tof-zone';
      cell.dataset.zone=String(index);
      return cell;
    }));
  }
  tof.zones.forEach((zone,index)=>{
    const row=index>>3, col=index%8;
    const monitored=!!brake && row<brake.rows && col>=brake.first_col && col<=brake.last_col;
    const cell=grid.children[index], distance=zone?.distance_m;
    let kind, description, value;
    delete cell.dataset.range;
    if(zone?.kind==='range' && Number.isFinite(distance) && distance>0){
      const cm=Math.round(distance*1000)/10;
      kind='range';
      validCount++;
      nearestCm=Math.min(nearestCm,cm);
      if(monitored && cm>=brake.min_range_m*100 && cm<=brake.max_range_m*100)forwardCm=Math.min(forwardCm,cm);
      cell.dataset.range=cm<=stopCm?'close':cm<=50?'near':'far';
      value=String(Math.ceil(cm));
      description=`${cm.toFixed(1)} cm`;
    }else if(zone?.kind==='no_target'){
      kind='empty';
      noTarget++;
      description='No target return';
      value='—';
    }else{
      kind='invalid';
      invalidCount++;
      description='Invalid reading';
      value='×';
    }
    cell.dataset.kind=kind;
    cell.textContent=value;
    cell.title=`Row ${row+1}, column ${col+1} · ${description}${monitored?' · Brake zone':''}`;
  });

  $('tof-nearest').textContent=validCount?`Nearest · ${nearestCm} cm`:
    noTarget===64?'No target returns':'No valid depth readings';
  // Keep sensor bookkeeping available on hover without filling the panel.
  grid.title='Distances in cm. — means no return; × means unavailable. '+[
    validCount && `${validCount} valid`,
    noTarget && `${noTarget} no target`,
    invalidCount && `${invalidCount} invalid`,
  ].filter(Boolean).join(' · ');
  $('tof-status').textContent='';
  if(tofSelection!==null)inspectTofZone(tofSelection);
  else $('tof-zone-readout').textContent='';
  if(brake){
    if(!Number.isFinite(tof.receive_age_s) || tof.receive_age_s>brake.max_age_s){
      forward.textContent='Forward brake · readings stale';
    }else if(!Number.isFinite(forwardCm)){
      forward.textContent='Forward brake · no usable central return';
    }else{
      forward.textContent=forwardCm<=stopCm
        ? `Forward brake · stop range at ${forwardCm} cm`
        : `Forward brake · ${forwardCm} cm in outline`;
      if(forwardCm<=stopCm)forward.dataset.range='close';
    }
  }
}
export function usesDirectControl(robot){
  return robot.control_transport==='stock_direct_webrtc'||robot.control_transport==='coordinated_ssh';
}

function renderHost(host){
  const name=host?.device_name||'Backend host';
  const jetson=host?.is_jetson===true;
  $('device-name').textContent=jetson?'Jetson':'Backend';
  $('device-name').title=name;
  // The board illustration depicts an Orin Nano; other hardware gets a neutral chip icon.
  const nano=jetson && /\bJetson Orin Nano\b/i.test(name);
  $('jetson-mark').hidden=!nano;
  $('host-mark').hidden=!host || nano;
  $('host-metrics-label').textContent=jetson?name:'Host';
  $('host-metrics-label').title=name;
  optionalMetric('host-cpu',Number.isFinite(host?.cpu_percent),reading(host?.cpu_percent,'%'));
  optionalMetric('host-gpu',Number.isFinite(host?.gpu_percent),reading(host?.gpu_percent,'%'));
  const memory=host?.memory;
  const hasMemory=Number.isFinite(memory?.used_mib)&&Number.isFinite(memory?.total_mib)&&memory.total_mib>0;
  optionalMetric('host-memory',hasMemory,hasMemory?`${(memory.used_mib/1024).toFixed(1)} / ${(memory.total_mib/1024).toFixed(1)} GiB`:'—');
  $('host-memory').title=Number.isFinite(memory?.available_mib)
    ?`Used / usable system RAM · ${(memory.available_mib/1024).toFixed(1)} GiB available.`+
      (jetson?' CPU and GPU share this memory on Jetson.':''):'';
  optionalMetric('host-temperature',Number.isFinite(host?.temperature_c),reading(host?.temperature_c,'°C',1));
}

export function renderMetrics(data,agentName='Hermes Agent'){
  const robot=data.robot||{},live=robot.camera_live,connected=robot.connected;
  const identity=data.connection?.schema==='microduck.connection.v1'?data.connection.robot:null;
  const simulated=identity?identity.mode==='simulation':robot.robot?.simulated===true;
  const name=identity?.name||'Microduck';
  $('robot-name').textContent=identity?name+({simulation:' · Simulation',physical:' · Physical'}[identity.mode]||''):
    simulated?'Microduck in Isaac Sim':'Microduck';
  $('robot-name').title=identity?.id||'';
  $('duck-device-name').textContent=identity?name+(identity.mode==='simulation'?' · Sim':''):
    simulated?'Microduck · Sim':'Microduck';
  renderHost(data.host);
  const simulationBrake=simulated && robot.robot?.sim_tof_telemetry_only!==true && robot.control_transport==='stock_direct_webrtc';
  renderTof(!connected&&robot.tof?{available:false,error:'Robot disconnected. Distance readings unavailable.'}:robot.tof,simulationBrake);
  const shared=robot.shared_control;
  const direct=usesDirectControl(robot),channel=shared?.connected_channel===true;
  const healthAvailable=!!connected && (direct?channel&&robot.health_fresh===true:robot.health_fresh!==false);
  const health=healthAvailable?(robot.health||{}):{},state=connected?(robot.state||{}):{};
  $('duck-status-dot').classList.toggle('online',!!connected);
  metric('robot-connection',connected?'Connected':'Disconnected',connected?'ready':'warn');
  // Label the simulator's nominal voltage-derived battery reading explicitly.
  const battery=health.battery?.percent;
  const hasBattery=connected && Number.isFinite(battery) && battery>=0 && battery<=100;
  metric('battery',hasBattery?reading(battery,'%')+(simulated?' (sim)':''):'—',hasBattery&&battery<20?'warn':'');
  $('battery').title=simulated?'Nominal simulated battery value; not a physical battery measurement.':'Reported robot battery charge.';
  // The walk controller can stand still; its policy name is not measured motion.
  metric('posture',state.safety?.fallen?'Fallen':{stand:'Standing',walk:'Standing',sit:'Sitting'}[state.policy]||state.policy||'—');
  $('posture').title=state.policy?`Controller policy: ${state.policy}. Posture does not indicate measured movement.`:'';
  const flag=state.safety?.fallen?'Fallen':state.safety?.picked_up?'Picked up':state.safety?.limp?'Relaxed':null;
  const limit=robot.limits?.cpu_temperature_c,tooHot=Number.isFinite(limit)&&health.cpu_temp_c>=limit;
  metric('robot-health',connected?(healthAvailable?flag||(tooHot?'Cooling':health.healthy===true?'Healthy':health.healthy===false?'Needs attention':'Waiting for health'):
    'Waiting for health'):'—',connected?(health.healthy===true&&!flag&&!tooHot?'ready':'warn'):'');
  $('robot-health').title=health.healthy===false&&typeof health.reason==='string'?health.reason:'';
  const throttled=Number.isFinite(health.cpu_throttle?.level)&&health.cpu_throttle.level>0;
  metric('duck-temperature',simulated?'N/A':reading(health.cpu_temp_c,'°C'),!simulated&&(tooHot||throttled)?'warn':'');
  $('duck-temperature').title=simulated?'No physical robot CPU in simulation. The Jetson temperature is shown separately.':
    throttled?'The robot reports CPU thermal throttling.':'Robot CPU temperature.';
  const dimensions=robot.video?.width&&robot.video?.height?`${robot.video.width} × ${robot.video.height} · `:'';
  metric('stream-info',robot.video_live&&robot.camera_signal==='test_pattern'?'Test video':live?
    dimensions+(Number.isFinite(robot.fps)?reading(robot.fps,' fps'):'Live'):connected?'Paused':'Offline');
  $('stream-info').title='Received robot camera resolution and frame rate.';
  metric('gamepad-state',shared?.available&&typeof shared.pad_connected==='boolean'?(shared.pad_connected?'Connected':'Disconnected'):'—');
  if(!connected){
    metric('shared-control-state',direct&&channel?'Waiting for telemetry':'—');
    $('shared-control-state').title='Waiting for the robot connection.';
  }else if(direct){
    metric('shared-control-state',shared?.owner==='hermes'?agentName:'Direct connection');
    $('shared-control-state').title=shared?.control_priority==='hermes'
      ?`${agentName} controls movement during its active command. Gamepad Stop and disable remain available.`
      :`${agentName} connects directly to the duck. Gamepad and other dashboard controls may still conflict.`;
  }else if(shared?.transport==='stock_browser_webrtc'){
    metric('shared-control-state',shared.owner==='hermes'?agentName:'Stock API');
    $('shared-control-state').title='No exclusive control: gamepad and other dashboards can conflict.';
  }else{
    metric('shared-control-state',shared?.available?(shared.owner==='hermes'?agentName:shared.ready?'Ready':shared.pad_connected?'Gamepad':'—'):'—');
    $('shared-control-state').title=shared?.owner==='hermes'?`${agentName} is controlling; gamepad input takes over.`:
      shared?.ready?`${agentName} can take control; gamepad input takes over.`:'Waiting for control readiness.';
  }
}
export function staleMetrics(){
  if(!$('tof-panel').hidden)renderTof({available:false,error:'Connection lost. Distance readings hidden.'});
  metric('robot-connection','Disconnected','warn');
  for(const id of ['battery','posture','robot-health','duck-temperature','gamepad-state','shared-control-state']){
    metric(id,'—');$(id).title='';
  }
  for(const id of ['host-cpu','host-gpu','host-memory','host-temperature'])optionalMetric(id,false,'—');
  metric('stream-info','Disconnected');
  $('host-memory').title='';$('stream-info').title='';$('robot-health').title='';
  $('duck-status-dot').classList.remove('online');
}

export function movementAvailability(robot, agentName){
  if(robot.execution_mode==='preview')return {blocked:true,title:'Preview · actions disabled',detail:'Chat tools are being validated. Robot movement and sound are disabled in this version.'};
  const health=robot.health||{},temp=health.cpu_temp_c,limit=robot.limits?.cpu_temperature_c;
  if(Number.isFinite(temp)&&Number.isFinite(limit)&&temp>=limit)return {
    blocked:true,title:`Duck too hot · ${temp.toFixed(1)}°C`,
    detail:`Movement is paused until the processor is below ${limit}°C. Status and Stop remain available.`};
  const minimum=robot.limits?.battery_min_percent;
  if(Number.isFinite(minimum)&&Number.isFinite(health.battery?.percent)&&health.battery.percent<minimum)return {blocked:true,title:'Battery low',detail:`Recharge above ${minimum}% before movement.`};
  if(health.healthy===false)return {blocked:true,title:'Robot needs attention',
    detail:(typeof health.reason==='string'&&health.reason.trim()?health.reason:'The robot reports that it is not healthy.')+' Status and Stop remain available.'};
  const shared=robot.shared_control;
  if(usesDirectControl(robot)){
    if(robot.control_transport==='coordinated_ssh'&&shared?.gamepad_required!==false&&!shared?.pad_connected)return {blocked:true,title:'Gamepad connection needed',detail:'Keep the gamepad connected and switched on. Stop remains available.'};
    if(robot.control_transport==='coordinated_ssh'&&!shared?.ready&&shared?.reason)return {blocked:true,title:'Movement paused',detail:shared.reason};
    if(!robot.connected||!shared?.ready)return {blocked:true,title:'Robot reconnecting',detail:'Waiting for fresh robot health and movement readings. Camera video is not required.'};
    if(robot.health_fresh===false||(robot.control_transport==='coordinated_ssh'&&robot.health_fresh!==true)||health.healthy!==true)return {blocked:true,title:'Waiting for robot health',detail:'Robot health readings are unavailable. Status and Stop remain available.'};
    return {blocked:false};
  }
  if(shared?.transport==='stock_browser_webrtc')return shared.ready?{blocked:false}:{blocked:true,title:'Control reconnecting',detail:'Keep the live camera dashboard open; waiting for fresh robot telemetry.'};
  if(shared&&!shared.available)return {blocked:true,title:'Shared control reconnecting',detail:'Movement is paused until the connection to the gamepad coordinator is restored.'};
  if(shared?.available&&shared.allow_without_gamepad&&!shared.viewer_connected)return {blocked:true,title:'Live dashboard needed',detail:'Wait for the live camera connection before sending a new movement request.'};
  if(shared?.available&&!shared.allow_without_gamepad&&!shared.pad_connected)return {blocked:true,title:'Gamepad connection needed',detail:`Keep the gamepad connected and switch it on. ${agentName} will be available when its controls are neutral.`};
  if(shared?.available&&shared.owner!=='hermes'&&!shared.ready)return {blocked:true,title:'Gamepad has control',detail:`Release the gamepad controls to let ${agentName} take a new request.`};
  return {blocked:false};
}

export function bindTofSelection() {
  $('tof-grid').addEventListener('click',event=>{
    if(event.target.dataset.zone!==undefined)inspectTofZone(Number(event.target.dataset.zone));
  });
  $('tof-grid').addEventListener('keydown',event=>{
    const index=tofSelection??27;
    const offsets={ArrowLeft:index%8?-1:0,ArrowRight:index%8<7?1:0,
      ArrowUp:index>7?-8:0,ArrowDown:index<56?8:0};
    if(!Object.hasOwn(offsets,event.key))return;
    event.preventDefault();
    inspectTofZone(index+offsets[event.key]);
  });

}
