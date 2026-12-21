// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

async ({host, serial, nonce, signal_port = 8443, simulation = false, approvedSkills = [], sim_tof_telemetry_only = false, state_hz = 10, frame_max_side = 768, limits}) => {
  const {WebSocket, RTCPeerConnection} = window.__directPeerConstructors;
  const simSkills = new Set(approvedSkills);
  // direct_peer.py passes the RPC allowlists and the operator's safety envelope.
  const reads = new Set(limits.reads), mutations = new Set(limits.mutations);
  const telemetryMaxAgeMs = limits.telemetry_max_age_seconds * 1000;
  const heartbeatMs = limits.approval_heartbeat_seconds * 1000;
  const pending = new Map(), retired = new Set();
  const pc = new RTCPeerConnection({iceServers: []}), ws = new WebSocket(`ws://${host}:${signal_port}`);
  let tofTelemetryOnly = false;
  let session = null, channel = null, started = false, closed = false, nextId = 0;
  let state = null, stamp = null, stateAt = 0, lease = null, acted = false;
  let tofPhase = 'idle', pendingTofFrame = null, lastTof = null;
  let cleanup = null, policies = null, policiesAt = 0, closing = false;
  let video = null, frameAt = 0, rotation = null, videoInfo = null;
  let videoSequence = 0, videoReportAt = performance.now(), videoReportFrames = 0, videoReportPending = false;
  let readyResolve, failureReject;
  const ready = new Promise(resolve => {readyResolve = resolve;});
  const failure = new Promise((_, reject) => {failureReject = reject;});
  // Keep later failures handled after the connection race has completed.
  failure.catch(() => {});
  const emit = event => window.__directPeerEmit(nonce, event).catch(() => {});
  const fail = error => {
    if (closed) return;
    const message = String(error?.message || error);
    failureReject(new Error(message));
    emit({kind: 'disconnected', error: message});
  };
  const sendSignal = message => {
    if (closed || ws.readyState !== WebSocket.OPEN) throw new Error('Signalling unavailable');
    ws.send(JSON.stringify(message));
  };
  const fresh = () => state && performance.now() - stateAt < telemetryMaxAgeMs;
  const upright = () => fresh() && ['fallen', 'limp', 'picked_up'].every(k => state.safety?.[k] === false);
  const rolling = () => simulation && lease?.skill === 'roulade' && lease.phase === 1 &&
    fresh() && state.policy === 'roulade' && state.safety?.fallen === true &&
    state.safety?.limp === false && state.safety?.picked_up === false;
  const rpc = (method, params = {}, timeout = 500) => new Promise((resolve, reject) => {
    if (closed || channel?.readyState !== 'open') return reject(new Error('Control channel closed'));
    const id = ++nextId;
    const timer = setTimeout(() => {
      pending.delete(id); reject(new Error(`${method} timed out; completion unknown, do not retry`));
    }, timeout);
    pending.set(id, {resolve, reject, timer});
    try {channel.send(JSON.stringify({jsonrpc: '2.0', id, method, params}));}
    catch (error) {clearTimeout(timer); pending.delete(id); reject(error);}
  });
  const tofError = error => emit({kind: 'tof_error', error: String(error?.message || error)});
  const receiveTof = (frame, receivedWallMs) => {
    if (closed || !['subscribing', 'ready'].includes(tofPhase)) return;
    if (!frame || typeof frame !== 'object' || Array.isArray(frame)) {
      void tofError(new Error('Invalid ToF frame'));
      return;
    }
    if (frame.rows === 8 && frame.cols === 8 &&
        Array.isArray(frame.distance_mm) && frame.distance_mm.length === 64 &&
        Array.isArray(frame.status) && frame.status.length === 64 &&
        Number.isInteger(frame.seq) && Number.isInteger(frame.t_ns) &&
        (!lastTof || (frame.seq > lastTof.seq && frame.t_ns > lastTof.t_ns))) {
      lastTof = {...frame, receivedAt: performance.now()};
    }
    const event = {kind: 'tof_frame', frame, received_wall_ms: receivedWallMs};
    // Notifications can precede the RPC reply or arrive while its IPC binding is
    // still running. Keep only the newest frame until metadata reaches Python.
    if (tofPhase === 'subscribing') pendingTofFrame = event;
    else void emit(event);
  };
  const subscribeTof = async () => {
    if (closed || tofPhase !== 'idle') return;
    tofPhase = 'subscribing';
    try {
      const result = await rpc('tof.stream', {}, 3000);
      if (closed) return;
      await emit({kind: 'tof_subscription', result});
      if (closed) return;
      tofPhase = 'ready';
      if (pendingTofFrame) {
        const event = pendingTofFrame;
        pendingTofFrame = null;
        await emit(event);
      }
    } catch (error) {
      tofPhase = 'failed'; pendingTofFrame = null;
      if (!closed) await tofError(error);
    }
  };
  const stopOnce = async reason => {
    if (!acted) return;
    acted = false;
    try {
      const result = await rpc('robot.stop', {}, 500);
      if (result?.accepted !== true) throw new Error('robot.stop was not accepted');
      await emit({kind: 'watchdog_stop', reason, result});
    } catch (error) {acted = true; await emit({kind: 'watchdog_stop', reason, error: String(error.message || error)}); throw error;}
  };
  const postureReady = (maxAge = 5000, allowSeated = false) => fresh() && performance.now() - policiesAt < maxAge &&
    policies?.homed === true && policies?.enabled === true && policies.mode === 'walk' &&
    (policies.sitting === false && ['stand', 'walk'].includes(state.policy) ||
     allowSeated && policies.sitting === true && state.policy === 'sit');
  const retire = () => {
    if (lease) retired.add(lease.token);
    lease = null;
  };
  const drain = reason => {
    if (!cleanup) {
      cleanup = stopOnce(reason).then(() => {cleanup = null;});
    }
    return cleanup;
  };
  // The corridor and stop distance come from tof_protocol.FORWARD_BRAKE.
  // Invalid or stale readings cannot authorize a standard simulator forward command.
  const brake = limits.forward_brake, stopMm = brake.stop_distance_m * 1000;
  const forwardBrake = now => {
    if (tofPhase !== 'ready' || !lastTof || now - lastTof.receivedAt > brake.max_age_s * 1000)
      return 'Forward movement blocked: ToF readings are unavailable or stale';
    let nearest = Infinity;
    for (let row = 0; row < brake.rows; row++) {
      for (let col = brake.first_col; col <= brake.last_col; col++) {
        const zone = row * 8 + col, mm = lastTof.distance_mm[zone];
        if ([5, 9].includes(lastTof.status[zone]) && Number.isInteger(mm) &&
            mm >= brake.min_range_m * 1000 && mm <= brake.max_range_m * 1000)
          nearest = Math.min(nearest, mm);
      }
    }
    if (!Number.isFinite(nearest)) return 'Forward movement blocked: no valid central ToF return';
    if (nearest <= stopMm) return `ToF brake: obstacle at ${nearest} mm (stop threshold ${stopMm} mm)`;
    return null;
  };
  const watchdog = setInterval(() => {
    const now = performance.now();
    if (lease && (now >= lease.heartbeat || now >= lease.deadline || (!upright() && !rolling()))) {
      retire(); void drain('Lease, movement deadline, telemetry, or upright state ended').catch(() => {});
    } else if (lease && lease.motionDeadline !== null && !lease.motionExpired) {
      const brakeReason = lease.guardForward ? forwardBrake(now) : null;
      if (brakeReason || now >= lease.motionDeadline) {
        lease.brakeReason = brakeReason;
        lease.motionExpired = true;
        void drain(brakeReason || 'Approved movement duration ended').catch(() => {});
      }
    }
  }, 25);
  const connectionTimer = setTimeout(() => fail(new Error('WebRTC connection timed out')), 18000);
  pc.onicecandidate = event => {
    if (!closed && session && event.candidate && ws.readyState === WebSocket.OPEN) {
      sendSignal({type: 'peer', sessionId: session, ice: {candidate: event.candidate.candidate,
        sdpMLineIndex: event.candidate.sdpMLineIndex}});
    }
  };
  const publishVideoInfo = info => {
    videoInfo = info;
    rotation = ((info?.rotate || 0) % 360 + 360) % 360;
    void emit({kind: 'video_info', info});
  };
  pc.ontrack = event => {
    if (event.track.kind !== 'video' || video) return;
    video = document.createElement('video');
    video.muted = true; video.playsInline = true;
    video.srcObject = event.streams[0] || new MediaStream([event.track]);
    const stamp = () => {
      if (closed) return;
      frameAt = performance.now(); videoSequence++; videoReportFrames++;
      const elapsed = frameAt - videoReportAt;
      // Display-only telemetry from the decoder already used for vision. One
      // outstanding report bounds IPC work; no pixels or extra peer are needed.
      if (elapsed >= 500 && !videoReportPending) {
        const quarter = rotation === 90 || rotation === 270;
        const report = {kind: 'video_status', sequence: videoSequence, received_wall_ms: Date.now(),
          width: quarter ? video.videoHeight : video.videoWidth,
          height: quarter ? video.videoWidth : video.videoHeight,
          fps: videoReportFrames * 1000 / elapsed};
        videoReportFrames = 0; videoReportAt = frameAt; videoReportPending = true;
        void emit(report).finally(() => {videoReportPending = false;});
      }
      video.requestVideoFrameCallback(stamp);
    };
    video.requestVideoFrameCallback(stamp);
    document.body.append(video);
    video.play().catch(() => {});
  };
  const grabFrame = async () => {
    if (!video || video.readyState < 2 || !video.videoWidth) throw new Error('No camera frames from the robot');
    const age = performance.now() - frameAt;
    if (!frameAt || age > 1000) throw new Error('Robot camera frames are stale');
    // The head camera is mounted sideways; media.video reports the upright rotation, as the dashboard uses.
    if (!videoInfo) publishVideoInfo(await rpc('media.video', {}, 1000));
    const scale = Math.min(1, frame_max_side / Math.max(video.videoWidth, video.videoHeight));
    const w = Math.round(video.videoWidth * scale), h = Math.round(video.videoHeight * scale);
    const quarter = rotation === 90 || rotation === 270;
    const canvas = document.createElement('canvas');
    canvas.width = quarter ? h : w; canvas.height = quarter ? w : h;
    const context = canvas.getContext('2d');
    context.translate(canvas.width / 2, canvas.height / 2); context.rotate(rotation * Math.PI / 180);
    context.drawImage(video, -w / 2, -h / 2, w, h);
    const jpeg = canvas.toDataURL('image/jpeg', 0.85).split(',', 2)[1];
    return {accepted: true, jpeg_base64: jpeg, width: canvas.width, height: canvas.height, rotation,
            intrinsics: videoInfo.intrinsics ? {...videoInfo.intrinsics, width: videoInfo.width, height: videoInfo.height} : null,
            raw_width: video.videoWidth, raw_height: video.videoHeight, frame_age_ms: Math.round(age)};
  };
  pc.onconnectionstatechange = () => {
    if (!closed && ['failed', 'disconnected', 'closed'].includes(pc.connectionState)) fail(new Error('WebRTC disconnected'));
  };
  pc.ondatachannel = event => {
    if (event.channel.label !== 'control') {event.channel.close(); return;}
    if (channel) {event.channel.close(); fail(new Error('Duplicate control channel')); return;}
    channel = event.channel;
    channel.onopen = readyResolve;
    if (channel.readyState === 'open') readyResolve();
    channel.onclose = () => fail(new Error('Control channel closed'));
    channel.onerror = () => fail(new Error('Control channel error'));
    channel.onmessage = event => {
      const receivedWallMs = Date.now();
      try {
        const message = JSON.parse(event.data);
        if (message.method === 'tof.frame' && message.id == null) {
          receiveTof(message.params, receivedWallMs);
          return;
        }
        if (message.method === 'media.video' && message.id == null) {
          publishVideoInfo(message.params);
          return;
        }
        if (message.method === 'robot.state' && message.id == null) {
          const value = message.params, next = value?.t;
          if (typeof next !== 'number' || !Number.isFinite(next) || next < 0) throw new Error('Invalid telemetry timestamp');
          if (stamp !== null && next < stamp) throw new Error('Robot clock reset');
          if (stamp === null || next > stamp) {
            stamp = next; state = value; stateAt = performance.now();
            emit({kind: 'telemetry', state: value, received_wall_ms: receivedWallMs});
          }
        }
        const item = pending.get(message.id);
        if (item) {
          clearTimeout(item.timer); pending.delete(message.id);
          if (message.error || message.result?.accepted === false) item.reject(new Error(JSON.stringify(message.error || message.result)));
          else if (!message.result || typeof message.result !== 'object') item.reject(new Error('Invalid RPC result'));
          else item.resolve(message.result);
        }
      } catch (error) {fail(error);}
    };
  };
  ws.onmessage = async event => {
    try {
      if (closed) return;
      const message = JSON.parse(event.data);
      if (message.type === 'welcome') sendSignal({type: 'list'});
      else if (message.type === 'list' && !started) {
        const matches = (message.producers || []).filter(p => p.meta?.serial === serial);
        if (matches.length !== 1 || typeof matches[0].id !== 'string') throw new Error('Expected robot identity not uniquely present');
        const producer = matches[0];
        if ((producer.meta?.simulated === 'true') !== simulation) throw new Error('Robot physical/simulation identity mismatch');
        tofTelemetryOnly = simulation && producer.meta.simulated === 'true' && host === '127.0.0.1' && sim_tof_telemetry_only === true;
        started = true;
        await emit({kind: 'identity', robot: {serial: producer.meta.serial, name: producer.meta.name,
          producer_id: producer.id, simulated: producer.meta.simulated === 'true', sim_tof_telemetry_only: tofTelemetryOnly, release: producer.meta.release, api_version: producer.meta.api_version}});
        sendSignal({type: 'startSession', peerId: producer.id});
      } else if (message.type === 'sessionStarted') {
        if (!started || session || typeof message.sessionId !== 'string') throw new Error('Unexpected signalling session');
        session = message.sessionId;
      } else if (message.type === 'peer') {
        if (!session || message.sessionId !== session) throw new Error('Signalling session mismatch');
        if (message.sdp) {
          if (message.sdp.type !== 'offer') throw new Error('Expected robot SDP offer');
          await pc.setRemoteDescription(message.sdp);
          await pc.setLocalDescription(await pc.createAnswer());
          if (!closed) sendSignal({type: 'peer', sessionId: session,
            sdp: {type: 'answer', sdp: pc.localDescription.sdp}});
        } else if (message.ice?.candidate) await pc.addIceCandidate(message.ice);
      } else if (['endSession', 'error', 'sessionRejected'].includes(message.type)) throw new Error(message.reason || message.type);
    } catch (error) {fail(error);}
  };
  ws.onerror = () => fail(new Error('Stock signalling failed'));
  ws.onclose = () => fail(new Error('Stock signalling closed'));
  window.__directPeerClose = async () => {
    if (closed) return;
    closing = true;
    retire(); await drain('Peer closing').catch(() => {});
    closed = true; clearTimeout(connectionTimer); clearInterval(watchdog);
    pendingTofFrame = null;
    for (const item of pending.values()) {clearTimeout(item.timer); item.reject(new Error('Peer closed'));}
    pending.clear();
    if (session && ws.readyState === WebSocket.OPEN) {
      try {ws.send(JSON.stringify({type: 'endSession', sessionId: session}));} catch (_) {}
    }
    pc.close(); ws.close();
  };
  window.__directPeerRequest = async request => {
    const {method, params, token, expires_ms} = request;
    const now = performance.now();
    if (closed || !Number.isFinite(expires_ms) || Date.now() >= expires_ms) throw new Error('RPC expired before dispatch');
    const remaining = Math.min(3000, expires_ms - Date.now());
    const finite = v => typeof v === 'number' && Number.isFinite(v);
    const exact = (a, b) => a && Object.keys(a).length === Object.keys(b).length &&
      Object.entries(b).every(([k, v]) => a[k] === v);
    if (method === '__lease') {
      if (closing || cleanup || lease || retired.has(params.token) || !upright()) throw new Error('Lease unavailable or already used');
      if (typeof params.token !== 'string' || !params.token || !finite(params.duration_seconds) || params.duration_seconds < 0 ||
          !finite(params.preparation_seconds) || params.preparation_seconds <= 0) throw new Error('Invalid lease bounds');
      const lifetime = params.preparation_seconds + params.duration_seconds + limits.approval_expiry_grace_seconds;
      if (params.skill !== undefined) {
        if (!simulation || !simSkills.has(params.skill) || params.duration_seconds !== 0 ||
            !exact(params, {token: params.token, duration_seconds: 0, preparation_seconds: params.preparation_seconds, skill: params.skill}))
          throw new Error('Invalid simulator policy lease');
      } else if (params.gaze_heading !== undefined) {
        if (!finite(params.gaze_heading) || Math.abs(params.gaze_heading) > Math.PI || !(params.duration_seconds > 0) ||
            !exact(params, {token: params.token, duration_seconds: params.duration_seconds,
                            preparation_seconds: params.preparation_seconds, gaze_heading: params.gaze_heading}))
          throw new Error('Invalid tracking turn lease');
      } else if (Object.keys(params).some(k => !['token', 'duration_seconds', 'preparation_seconds'].includes(k))) {
        throw new Error('Unexpected stock lease parameters');
      }
      lease = {...params, token: params.token, heartbeat: now + heartbeatMs, deadline: now + lifetime * 1000,
        duration: params.duration_seconds, motionDeadline: null, motionExpired: false, poseReleased: false, phase: 0};
      return {accepted: true};
    }
    if (method === '__heartbeat') {
      if (!lease || params.token !== lease.token) throw new Error(retired.has(params.token) ? 'Lease ended' : 'Lease token mismatch');
      if (now >= lease.heartbeat || now >= lease.deadline || (!upright() && !rolling())) {
        retire(); await drain('Lease heartbeat refused'); throw new Error('Lease ended');
      }
      lease.heartbeat = Math.min(now + heartbeatMs, lease.deadline);
      return {accepted: true};
    }
    if (method === '__release') {
      if (!lease || params.token !== lease.token) {
        if (cleanup) await cleanup;
        return {accepted: true, retired: true};
      }
      retire(); await drain('Lease released'); return {accepted: true};
    }
    if (method === '__frame') return await grabFrame();
    if (!reads.has(method) && !mutations.has(method)) throw new Error('RPC not allowed');
    if (method === 'robot.stop' && !token) {
      retire(); if (cleanup) {await cleanup.catch(() => {}); cleanup = null;}
      acted = true; await drain('Emergency Stop'); return {accepted: true};
    }
    if (method === 'robot.stop' && lease && token === lease.token && cleanup) {
      await cleanup;
      return {accepted: true};
    }
    if (mutations.has(method)) {
      if (lease && token === lease.token && method !== 'robot.stop' && lease.brakeReason)
        throw new Error(lease.brakeReason);
      if (closing || cleanup || !lease || token !== lease.token || now >= lease.heartbeat || now >= lease.deadline || !upright()) throw new Error('Fresh authorized lease required');
      if (method !== 'robot.stop' && lease.motionExpired) throw new Error('Approved movement has already ended');
      if (lease.skill && method !== 'robot.stop') {
        if (method !== 'robot.do' || !exact(params, {skill: lease.skill}) || lease.phase || !postureReady(telemetryMaxAgeMs, true))
          throw new Error('RPC outside the approved simulator policy or posture is unverified');
        lease.phase++;
      } else if (method === 'robot.do' && params.skill !== 'sit_toggle') {
        throw new Error('RPC requires a dedicated approval');
      }
      if (method === 'robot.pose') {
        if (!exact(params, {active: false}) || !(lease.duration > 0) || lease.poseReleased || lease.motionDeadline !== null) throw new Error('Body-pose release is outside walking preparation');
        lease.poseReleased = true;
      }
      if (method === 'robot.move') {
        if (simulation && !tofTelemetryOnly && params.vx > 0) {
          const reason = forwardBrake(now);
          if (reason) {
            lease.brakeReason = reason;
            lease.motionExpired = true;
            await drain(reason);
            throw new Error(reason);
          }
          lease.guardForward = true;
        }
        if (!(lease.duration > 0)) throw new Error('No timed movement authorized');
        if (lease.motionDeadline === null) lease.motionDeadline = now + lease.duration * 1000;
        if (now >= lease.motionDeadline) throw new Error('Approved movement duration ended');
        if (lease.gaze_heading !== undefined) {
          if (!Array.isArray(state.head) || state.head.length !== 4 || !state.head.every(finite))
            throw new Error('Tracking requires measured head pose');
          let [neck_pitch, head_pitch, head_yaw, head_roll] = lease.initialHead ??= state.head.slice();
          if (params.vx < 0 || params.vy !== 0 || !params.vyaw || !finite(state.odom?.yaw))
            throw new Error('Tracking requires a turning gait and measured body pose');
          const error = lease.gaze_heading - state.odom.yaw;
          head_yaw = Math.max(-1.25, Math.min(1.25, Math.atan2(Math.sin(error), Math.cos(error))));
          const gaze = await rpc('robot.head', {neck_pitch, head_pitch, head_yaw, head_roll}, 250);
          const checkedAt = performance.now();
          if (gaze.accepted !== true || lease?.token !== token || closing || cleanup || lease.motionExpired ||
              !upright() || Date.now() >= expires_ms || checkedAt >= Math.min(lease.heartbeat, lease.deadline, lease.motionDeadline))
            throw new Error('Tracking lease ended before the next movement');
        }
      }
      if (!['robot.stop', 'robot.sound', 'robot.look'].includes(method)) acted = true;
      if (method === 'robot.stop' && lease.motionDeadline !== null) lease.motionExpired = true;
    }
    const result = await rpc(method, params, Math.max(1, Math.min(reads.has(method) ? 3000 : 500, remaining)));
    if (method === 'robot.look') {
      const joints = ['neck_pitch', 'head_pitch', 'head_yaw', 'head_roll'];
      if (!result.head || Object.keys(result.head).length !== joints.length ||
          !joints.every(k => typeof result.head[k] === 'number' && Number.isFinite(result.head[k])) ||
          typeof result.clamped !== 'boolean') throw new Error('Invalid firmware gaze result');
      return {...result, accepted: true};
    }
    if (mutations.has(method) && result.accepted !== true) throw new Error('Robot did not acknowledge acceptance');
    if (method === 'robot.stop') acted = false;
    if (method === 'robot.policies') {policies = result; policiesAt = performance.now();}
    return result;
  };
  await Promise.race([ready, failure]);
  clearTimeout(connectionTimer);
  await rpc('robot.subscribe', {hz: state_hz}, 3000);
  await emit({kind: 'connected'});
  // Sensor availability never holds up the control connection. One subscription
  // uses this same channel, with metadata/frames handled independently of motion.
  void subscribeTof();
  if (!videoInfo) void rpc('media.video', {}, 1000).then(publishVideoInfo).catch(() => {});
  return {connected: true};
}
