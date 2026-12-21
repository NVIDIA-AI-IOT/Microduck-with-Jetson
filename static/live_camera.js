// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/* The PC receives video directly. Only an explicitly requested JPEG goes to Nano. */
'use strict';
// Recognize the known GStreamer SMPTE fallback, not arbitrary colourful scenes.
// This is a diagnostic, not proof of camera provenance: a non-match is unknown.
// Coordinates are fractions of the unrotated decoded frame; no robot-specific
// resolution, identity or firmware setting is assumed.
function isMicroDuckTestPattern(data,width,height){
  if(width<28||height<20||data.length!==width*height*4)return false;
  const bars=[[1,1,1],[1,1,0],[0,1,1],[0,1,0],[1,0,1],[1,0,0],[0,0,1]];
  const matches=(x,y,rgb)=>{
    const offset=(Math.floor(y*height)*width+Math.floor(x*width))*4;
    return rgb.every((high,c)=>high?data[offset+c]>170:data[offset+c]<85);
  };
  // Sample the interior of every bar at several heights and widths. Require
  // the lower white/black patches as well, rather than matching colours alone.
  for(let bar=0;bar<7;bar++)for(const dx of [.3,.5,.7])for(const y of [.15,.4,.55]){
    if(!matches((bar+dx)/7,y,bars[bar]))return false;
  }
  return matches(.22,.85,[1,1,1])&&matches(.53,.85,[0,0,0])&&matches(.60,.85,[0,0,0]);
}
window.DuckCamera=(()=>{
  const video=document.getElementById('camera-feed');
  const client=Array.from(crypto.getRandomValues(new Uint8Array(16)),v=>v.toString(16).padStart(2,'0')).join('');
  let config=null,token='',ws=null,pc=null,channel=null,sessionId=null,connecting=false;
  let retryAt=0,rotation=0,frameAt=0,sequence=0,fps=0,rateAt=0,rateFrames=0;
  let polling=false,capturing=false,lastCapture='',closed=false,lastError='';
  let visible=true,failures=0,connectionTimer=null;
  // A view-only laptop peer is unnecessary behind the RTX scene or in a hidden
  // tab. Native camera capture and robot control remain on the backend.
  const wanted=()=>config&&(!config.viewOnly||(visible&&!document.hidden));
  let signal='unverified',signalAt=0;
  const signalCanvas=document.createElement('canvas');signalCanvas.width=70;signalCanvas.height=40;
  const signalContext=signalCanvas.getContext('2d',{alpha:false,willReadFrequently:true});
  function inspectSignal(now){
    signalAt=now;signal='unverified';
    try{
      signalContext.drawImage(video,0,0,70,40);
      if(isMicroDuckTestPattern(signalContext.getImageData(0,0,70,40).data,70,40))signal='test_pattern';
    }catch(_){/* Canvas failure is unknown, never a verified physical camera. */}
    return signal;
  }
  function layout(){
    if(!video.videoWidth)return;
    const box=video.parentElement.getBoundingClientRect(),quarter=rotation===90||rotation===270;
    const w=quarter?video.videoHeight:video.videoWidth,h=quarter?video.videoWidth:video.videoHeight;
    const fill=video.parentElement.classList.contains('fill');
    const scale=(fill?Math.max:Math.min)(box.width/w,box.height/h);
    video.style.width=video.videoWidth*scale+'px';video.style.height=video.videoHeight*scale+'px';
    video.style.transform=`translate(-50%,-50%) rotate(${rotation}deg)`;
  }
  new ResizeObserver(layout).observe(video.parentElement);
  video.addEventListener('loadedmetadata',layout);
  function videoFrame(now){
    if(pc&&pc.connectionState==='connected'){
      frameAt=now;sequence++;rateFrames++;failures=0;
      // Tiny readback stays on the viewing PC. No extra video reaches Jetson.
      if(!signalAt||now-signalAt>=1000)inspectSignal(now);
      if(now-rateAt>=1000){fps=rateFrames*1000/(now-rateAt);rateAt=now;rateFrames=0;}
    }
    if(!closed)video.requestVideoFrameCallback(videoFrame);
  }
  video.requestVideoFrameCallback(videoFrame);
  function close(reason=''){
    if(connectionTimer!==null){clearTimeout(connectionTimer);connectionTimer=null;}
    if(config&&!config.viewOnly)window.DuckControl?.detach();
    const old=ws;ws=null;const peer=pc;pc=null;channel=null;
    if(old){old.onclose=null;old.onerror=null;
      if(old.readyState===1&&sessionId)old.send(JSON.stringify({type:'endSession',sessionId}));old.close();}
    if(peer){peer.onconnectionstatechange=null;peer.ontrack=null;peer.onicecandidate=null;peer.ondatachannel=null;peer.close();}
    video.srcObject=null;sessionId=null;frameAt=0;connecting=false;lastError=reason;
    if(reason)failures=Math.min(failures+1,5);
    retryAt=Date.now()+(reason?Math.min(30000,2500*2**(failures-1)):0);
    signal='unverified';signalAt=0;
  }
  function connect(){
    if(!wanted()||connecting||pc||Date.now()<retryAt||closed)return;
    // Nano owns direct/coordinated control. This additional browser peer only watches
    // video; it must never attach to the legacy command relay.
    const viewOnly=config.viewOnly;
    connecting=true;let started=false,robotSerial=null;const peer=new RTCPeerConnection({iceServers:[]});pc=peer;
    const socket=new WebSocket(`ws://${config.host}:${config.port}`);ws=socket;
    const send=data=>{if(pc===peer&&ws===socket&&socket.readyState===1)socket.send(JSON.stringify(data));};
    connectionTimer=setTimeout(()=>{if(pc===peer&&!frameAt)close('Camera connection timed out');},20000);
    peer.ontrack=event=>{if(pc===peer&&event.track.kind==='video'){
      video.srcObject=event.streams[0]||new MediaStream([event.track]);video.play().catch(e=>{lastError=e.message;});}};
    peer.onicecandidate=event=>{if(event.candidate)send({type:'peer',sessionId,ice:{candidate:event.candidate.candidate,sdpMLineIndex:event.candidate.sdpMLineIndex}});};
    peer.onconnectionstatechange=()=>{
      if(pc!==peer)return;
      // ICE success does not guarantee that the camera produces video. Keep the
      // first-frame timeout armed so a connected but empty stream can recover.
      if(peer.connectionState==='connected'){connecting=false;lastError='';}
      if(['failed','disconnected','closed'].includes(peer.connectionState))close('Camera connection lost');
    };
    peer.ondatachannel=event=>{
      if(pc!==peer||event.channel.label!=='control')return;
      channel=event.channel;
      if(!viewOnly)window.DuckControl?.attach(channel,robotSerial,client);
      channel.onopen=()=>{channel.send(JSON.stringify({jsonrpc:'2.0',id:1,method:'media.video',params:{}}));if(!viewOnly)window.DuckControl?.open();};
      channel.onclose=()=>{if(pc===peer)close('Control channel closed');};
      channel.onmessage=event=>{try{
        if(pc!==peer)return;
        const m=JSON.parse(event.data);const info=m.method==='media.video'?m.params:m.id===1?m.result:null;
        if(!viewOnly)window.DuckControl?.message(m);
        if(info){rotation=((info.rotate||0)%360+360)%360;layout();}
      }catch(_){}};
    };
    socket.onmessage=async event=>{try{
      if(pc!==peer)return;
      const m=JSON.parse(event.data);
      if(m.type==='welcome')send({type:'list'});
      else if(m.type==='list'&&!started){
        const producers=m.producers.filter(p=>p.meta?.serial&&(!config.serial||p.meta.serial===config.serial)
          &&(p.meta.simulated==='true')===config.simulation);
        if(producers.length!==1)throw new Error('Expected MicroDuck identity not found');
        robotSerial=producers[0].meta.serial;started=true;send({type:'startSession',peerId:producers[0].id});
      }else if(m.type==='sessionStarted')sessionId=m.sessionId;
      else if(m.type==='peer'){
        if(m.sessionId!==sessionId)throw new Error('Camera session mismatch');
        if(m.sdp){await peer.setRemoteDescription(m.sdp);await peer.setLocalDescription(await peer.createAnswer());
          send({type:'peer',sessionId,sdp:{type:'answer',sdp:peer.localDescription.sdp}});}
        else if(m.ice?.candidate)await peer.addIceCandidate(m.ice);
      }else if(['endSession','error','sessionRejected'].includes(m.type))throw new Error(m.reason||m.type);
    }catch(e){if(pc===peer)close(e.message);}};
    socket.onerror=()=>{if(pc===peer)close('Camera unavailable. Allow local-network access if your browser asks.');};
    socket.onclose=()=>{if(pc===peer)close('Camera signalling closed');};
  }
  async function capture(request){
    if(capturing||lastCapture===request.id)return;
    lastCapture=request.id;capturing=true;
    try{
      await new Promise((resolve,reject)=>{
        const timer=setTimeout(()=>reject(new Error('No new camera frame')),800);
        video.requestVideoFrameCallback(()=>{clearTimeout(timer);resolve();});
      });
      if(!frameAt||performance.now()-frameAt>=250)throw new Error('Camera frame is stale');
      if(inspectSignal(performance.now())==='test_pattern')throw new Error('Test video detected; no camera image was sent');
      const canvas=document.createElement('canvas'),quarter=rotation===90||rotation===270;
      const scale=Math.min(1,512/Math.max(video.videoWidth,video.videoHeight));
      const w=Math.round(video.videoWidth*scale),h=Math.round(video.videoHeight*scale);
      canvas.width=quarter?h:w;canvas.height=quarter?w:h;
      const context=canvas.getContext('2d',{alpha:false,willReadFrequently:true});
      context.translate(canvas.width/2,canvas.height/2);context.rotate(rotation*Math.PI/180);
      const capturedAt=frameAt;context.drawImage(video,-w/2,-h/2,w,h);
      // Encode this small still immediately. toBlob's idle scheduling can delay
      // a background PC tab enough that a freshly captured image becomes stale.
      const encoded=atob(canvas.toDataURL('image/jpeg',.85).split(',')[1]);
      const bytes=Uint8Array.from(encoded,c=>c.charCodeAt(0));
      const blob=new Blob([bytes],{type:'image/jpeg'});
      canvas.width=canvas.height=0;
      const age=performance.now()-capturedAt;
      if(!blob||age>=250)throw new Error('Snapshot became stale before upload');
      const response=await fetch('/api/camera/frame/'+request.id,{method:'POST',headers:{
        'Content-Type':'image/jpeg','X-Duck-Token':token,'X-Camera-Client':client,'X-Frame-Age-Ms':String(age),
        'X-Camera-Rotation':String(rotation),'X-Camera-Raw-Width':String(video.videoWidth),'X-Camera-Raw-Height':String(video.videoHeight)},body:blob});
      if(!response.ok)throw new Error('Snapshot was rejected');
    }catch(e){lastError=e.message;}finally{capturing=false;}
  }
  async function heartbeat(){
    if(!token||polling||closed||!wanted())return;
    connect();polling=true;
    const polledPeer=pc;
    const age=frameAt?performance.now()-frameAt:1e6,quarter=rotation===90||rotation===270;
    // Transport identity must not toggle on a delayed frame. The server checks
    // frame age independently and stops control if fresh frames stop arriving.
    const live=!!pc&&pc.connectionState==='connected'&&!!frameAt;
    try{
      const response=await fetch('/api/camera/poll',{method:'POST',headers:{'Content-Type':'application/json','X-Duck-Token':token},
        body:JSON.stringify({client,live,sequence,age_ms:age,fps,signal,width:quarter?video.videoHeight:video.videoWidth,height:quarter?video.videoWidth:video.videoHeight})});
      if(response.ok){const data=await response.json();if(pc===polledPeer&&data.owner&&data.capture)capture(data.capture);}
    }catch(_){}finally{polling=false;}
    // Frames can arrive (or the peer can change) while the HTTP poll is pending.
    // Diagnose the current peer using its latest frame, never the pre-poll age.
    if(pc===polledPeer&&frameAt&&performance.now()-frameAt>4000)close('Camera frames stalled');
  }
  function syncVisibility(){
    if(!wanted()){if(pc||ws)close();}
    else connect();
  }
  setInterval(heartbeat,120);
  document.addEventListener('visibilitychange',syncVisibility);
  window.addEventListener('pagehide',()=>{closed=true;close();});
  return {update(robot,csrf,options={}){
            token=csrf;
            if(typeof options.visible==='boolean')visible=options.visible;
            if(!robot.camera_host){close();config=null;return;}
            const next={host:robot.camera_host,port:robot.camera_signal_port||8443,serial:robot.camera_serial,simulation:robot.camera_simulation===true,viewOnly:['stock_direct_webrtc','coordinated_ssh'].includes(robot.control_transport)};
            if(!next.viewOnly)window.DuckControl?.update(csrf);
            if(!config||Object.keys(next).some(key=>next[key]!==config[key])){
              close();config=next;retryAt=0;failures=0;
            }
            syncVisibility();
          },
          setVisible(value){visible=!!value;syncVisibility();},
          layout,status(){return {live:!!frameAt&&performance.now()-frameAt<250,signal,sequence,fps,error:lastError};}};
})();
