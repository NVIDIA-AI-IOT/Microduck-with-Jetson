// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* One stock WebRTC channel shared with video. No model or user-text parsing. */
'use strict';
window.DuckControl=(()=>{
  let channel=null,connection=null,serial=null,client=null,token='',session=null;
  let state=null,stateAt=0,tof=null,replies=[],pending=new Map(),polling=false;
  const allowed=new Set(['robot.health','robot.policies','robot.stop','robot.move',
    'robot.head','robot.do','robot.init','robot.enable','robot.sound']);
  function detach(){
    channel=null;connection=null;serial=null;session=null;state=null;stateAt=0;tof=null;
    pending.clear();replies=[];
  }
  function attach(next,identity,viewer){
    detach();channel=next;serial=identity;client=viewer;
    // LAN HTTP has getRandomValues but not randomUUID. This opaque connection
    // identity needs fresh secure randomness, not UUID formatting.
    connection=Array.from(crypto.getRandomValues(new Uint8Array(16)),v=>v.toString(16).padStart(2,'0')).join('');
  }
  function open(){
    // Subscriptions are reads. Connecting never enables, initializes or stands the robot.
    for(const [id,method,params] of [['state','robot.subscribe',{hz:10}],['tof','tof.stream',{}]])
      channel.send(JSON.stringify({jsonrpc:'2.0',id:'stock-'+id,method,params}));
  }
  function message(m){
    if(m.method==='robot.state'){
      if(!state||m.params.t>state.t){
        // Keep the relay bounded; skeleton/meshes never enter the control heartbeat.
        state=Object.fromEntries(['t','t_ns','policy','safety','move','head','joints','odom']
          .filter(k=>k in m.params).map(k=>[k,m.params[k]]));stateAt=performance.now();
      }else if(m.params.t<state.t){state=null;stateAt=0;}
    }
    if(m.id==='stock-tof'&&m.result?.accepted===true)tof={subscription:m.result,frame:null};
    if(m.method==='tof.frame'&&tof)tof.frame=m.params;
    const item=pending.get(m.id);
    if(item){pending.delete(m.id);replies.push({id:m.id,result:m.result,error:m.error||null});}
  }
  function execute(command,began,epoch){
    if(connection!==epoch||channel?.readyState!=='open')return;
    const fail=error=>replies.push({id:command.id,error});
    if(!allowed.has(command.method))return fail('Unsupported stock RPC');
    // Measure expiry from BEFORE the HTTP request. A delayed response cannot
    // extend the life of an intent. Expired commands are discarded, not replayed.
    if(!Number.isFinite(command.expires_ms)||performance.now()-began>=command.expires_ms)
      return fail('Command expired in transit; not sent');
    if(pending.has(command.id))return;
    pending.set(command.id,{deadline:began+command.expires_ms});
    channel.send(JSON.stringify({jsonrpc:'2.0',id:command.id,method:command.method,params:command.params}));
  }
  async function tick(){
    if(polling||!token||!state||channel?.readyState!=='open')return;
    polling=true;const epoch=connection,began=performance.now(),batch=replies;replies=[];
    try{
      const response=await fetch('/api/control/poll',{method:'POST',headers:{'Content-Type':'application/json','X-Duck-Token':token},
        body:JSON.stringify({client,connection,serial,state,age_ms:began-stateAt,replies:batch,tof}),
        signal:AbortSignal.timeout(500)});
      if(!response.ok)return;
      const result=await response.json();
      if(connection!==epoch||!result.owner)return;
      if(session!==result.session){pending.clear();session=result.session;}
      for(const command of result.commands||[])execute(command,began,epoch);
    }catch(_){/* Lost replies do not trigger action retries. Stock deadman remains active. */}
    finally{
      for(const [id,item] of pending)if(performance.now()>item.deadline)pending.delete(id);
      polling=false;
    }
  }
  setInterval(tick,50);
  return {attach,detach,open,message,update(csrf){token=csrf;}};
})();
