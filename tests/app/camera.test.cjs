// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const path = require('node:path');
const {test} = require('node:test');
const vm = require('node:vm');

function dashboardCamera() {
  let now = 1000, frame, nextPoll;
  const peers = [], sockets = [], polls = [], timers = new Map(), intervals = [], listeners = new Map();
  let timerId = 0, detachCount = 0;
  const video = {
    videoWidth: 640, videoHeight: 360, style: {}, srcObject: null,
    parentElement: {getBoundingClientRect: () => ({width: 640, height: 360}), classList: {contains: () => false}},
    addEventListener() {}, requestVideoFrameCallback(callback) {frame = callback;}, play: async () => {},
  };
  const document = {
    hidden: false, getElementById: () => video,
    addEventListener(name, handler) {listeners.set(name, handler);},
    createElement: () => ({getContext: () => ({drawImage() {}, getImageData: () => ({data: []})})}),
  };
  const window = {addEventListener() {}, DuckControl: {
    detach() {detachCount++;}, update() {}, attach() {}, open() {}, message() {},
  }};
  const context = {
    window, document, console, Uint8Array, crypto: {getRandomValues: value => value.fill(1)},
    Date: {now: () => now}, performance: {now: () => now},
    ResizeObserver: class {observe() {}},
    RTCPeerConnection: class {
      connectionState = 'new';
      constructor() {peers.push(this);}
      close() {this.connectionState = 'closed';}
    },
    WebSocket: class {
      readyState = 1; sent = [];
      constructor() {sockets.push(this);}
      send(value) {this.sent.push(JSON.parse(value));}
      close() {this.readyState = 3;}
    },
    setTimeout(callback, delay) {timers.set(++timerId, {callback, at: now + delay}); return timerId;},
    clearTimeout(id) {timers.delete(id);}, setInterval(callback) {intervals.push(callback);},
    fetch: async (...args) => {
      polls.push(args);
      if(nextPoll){const pending = nextPoll; nextPoll = null; await pending;}
      return {ok: true, json: async () => ({})};
    },
  };
  vm.runInNewContext(readFileSync(path.join(__dirname, '../../static/live_camera.js'), 'utf8'), context);
  return {
    camera: window.DuckCamera, peers, sockets, polls, video, timers,
    get detachCount() {return detachCount;},
    tick: () => intervals[0](), advance(ms) {now += ms;},
    holdNextPoll() {let release; nextPoll = new Promise(resolve => {release = resolve;}); return release;},
    visibility(hidden) {document.hidden = hidden; listeners.get('visibilitychange')();},
    frame() {frame(now);},
    fail() {const peer = peers.at(-1); peer.connectionState = 'failed'; peer.onconnectionstatechange();},
  };
}
const directRobot = {camera_host: '127.0.0.1', camera_signal_port: 8443,
  camera_serial: 'sim-duck-a', camera_simulation: true, control_transport: 'stock_direct_webrtc'};

test('RTX view never opens an unused laptop camera peer; robot POV opens and releases it', async () => {
  const view = dashboardCamera();
  view.camera.update(directRobot, 'csrf', {visible: false});
  await view.tick();
  assert.equal(view.peers.length, 0);
  assert.equal(view.polls.length, 0);
  view.camera.setVisible(true);
  assert.equal(view.peers.length, 1);
  await view.tick();
  assert.equal(view.polls.length, 1);
  view.camera.setVisible(false);
  assert.equal(view.peers[0].connectionState, 'closed');
  assert.equal(view.sockets[0].readyState, 3);
  assert.equal(view.timers.size, 0);
  view.advance(60000);
  view.camera.update(directRobot, 'csrf', {visible: false});
  await view.tick();
  assert.equal(view.peers.length, 1);
  assert.equal(view.polls.length, 1);
  assert.equal(view.detachCount, 0, 'backend-owned robot control must not be detached');
});

test('background view-only tabs release camera peers and reconnect when visible', () => {
  const view = dashboardCamera();
  view.camera.update(directRobot, 'csrf');
  view.visibility(true);
  assert.equal(view.peers[0].connectionState, 'closed');
  view.camera.update(directRobot, 'csrf');
  assert.equal(view.peers.length, 1);
  view.visibility(false);
  assert.equal(view.peers.length, 2);
  view.camera.update(directRobot, 'csrf');
  assert.equal(view.peers.length, 2, 'status polling must reuse the peer');
});

test('browser-owned robot control remains connected when its video is not displayed', async () => {
  const view = dashboardCamera();
  view.camera.update({...directRobot, control_transport: 'stock_browser_webrtc'}, 'csrf', {visible: false});
  assert.equal(view.peers.length, 1);
  view.visibility(true);
  view.camera.setVisible(false);
  await view.tick();
  assert.equal(view.peers[0].connectionState, 'new');
  assert.equal(view.polls.length, 1);
});

test('repeated camera failures back off and a received frame restores the short retry', async () => {
  const view = dashboardCamera();
  view.camera.update(directRobot, 'csrf');
  for (const delay of [2500, 5000, 10000, 20000, 30000, 30000]) {
    const count = view.peers.length;
    view.fail();
    view.advance(delay - 1);
    await view.tick();
    assert.equal(view.peers.length, count);
    view.advance(1);
    await view.tick();
    assert.equal(view.peers.length, count + 1);
  }
  view.peers.at(-1).connectionState = 'connected';
  view.frame();
  const count = view.peers.length;
  view.fail();
  view.advance(2500);
  await view.tick();
  assert.equal(view.peers.length, count + 1);
});

test('late tracks from a closed peer cannot replace the current video stream', () => {
  const view = dashboardCamera();
  view.camera.update(directRobot, 'csrf');
  const staleTrack = view.peers[0].ontrack;
  view.camera.setVisible(false);
  view.camera.setVisible(true);
  const stream = {name: 'current'};
  view.peers[1].ontrack({track: {kind: 'video'}, streams: [stream]});
  staleTrack({track: {kind: 'video'}, streams: [{name: 'stale'}]});
  assert.equal(view.video.srcObject, stream);
});

test('backend peer publishes measured video activity with bounded pending IPC', async () => {
  let now = 0, frame, peer, complete;
  const events = [];
  const video = {videoWidth: 640, videoHeight: 360, play: async () => {},
    requestVideoFrameCallback(callback) {frame = callback;}};
  const window = {
    __directPeerConstructors: {
      RTCPeerConnection: class {constructor() {peer = this;} close() {}},
      WebSocket: class {static OPEN = 1; readyState = 1; close() {}},
    },
    __directPeerEmit(_nonce, event) {
      events.push(event);
      return new Promise(resolve => {complete = resolve;});
    },
  };
  const start = vm.runInNewContext(readFileSync(path.join(__dirname, '../../duck_app/transport/peer.js'), 'utf8'), {
    window, document: {createElement: () => video, body: {append() {}}},
    performance: {now: () => now}, Date: {now: () => 100000 + now},
    setInterval() {}, setTimeout() {}, clearInterval() {}, clearTimeout() {},
  });
  start({host: '127.0.0.1', serial: 'duck-a', nonce: 'nonce', limits: {
    reads: [], mutations: [], forward_brake: {stop_distance_m: .2},
  }});
  peer.ontrack({track: {kind: 'video'}, streams: [{}]});
  for (now = 100; now <= 500; now += 100) frame();
  assert.equal(events.length, 1);
  assert.equal(events[0].kind, 'video_status');
  assert.equal(events[0].fps, 10);
  assert.equal(events[0].sequence, 5);
  assert.equal(events[0].received_wall_ms, 100500);
  assert.equal(events[0].width, 640);
  assert.equal(events[0].height, 360);
  for (now = 600; now <= 1500; now += 100) frame();
  assert.equal(events.length, 1, 'slow IPC must not enqueue repeated video reports');
  complete();
  await new Promise(resolve => setImmediate(resolve));
  now = 1600; frame();
  assert.equal(events.length, 2);
  assert.equal(events[1].sequence, 16);
  assert.equal(events[1].fps, 10);
  complete();
  await window.__directPeerClose();
  now = 2200; frame();
  assert.equal(events.length, 2, 'closed peers must stop reporting');
});


test('first frame arriving during a pending poll does not falsely stall the new camera peer', async () => {
  const view = dashboardCamera();
  view.camera.update(directRobot, 'csrf');
  const release = view.holdNextPoll();
  const polling = view.tick();  // No frame yet: the submitted age is the offline sentinel.
  view.advance(100);
  const peer = view.peers[0];
  peer.connectionState = 'connected';
  view.frame();
  release();
  await polling;
  assert.equal(peer.connectionState, 'connected');
  assert.equal(view.camera.status().error, '');
  assert.equal(view.camera.status().live, true);
});

test('a pending poll cannot stall a replacement peer using the previous peer age', async () => {
  const view = dashboardCamera();
  view.camera.update(directRobot, 'csrf');
  view.peers[0].connectionState = 'connected';
  view.frame();
  view.advance(5000);
  const release = view.holdNextPoll();
  const polling = view.tick();
  view.camera.setVisible(false);
  view.camera.setVisible(true);
  const replacement = view.peers[1];
  replacement.connectionState = 'connected';
  view.frame();
  release();
  await polling;
  assert.equal(replacement.connectionState, 'connected');
  assert.equal(view.camera.status().live, true);
});

test('removing the camera connection closes the old peer and clears its video', async () => {
  const view = dashboardCamera();
  view.camera.update(directRobot, 'csrf');
  view.peers[0].connectionState = 'connected';
  view.frame();
  view.video.srcObject = {oldStream:true};
  view.camera.update({}, '');
  assert.equal(view.peers[0].connectionState, 'closed');
  assert.equal(view.video.srcObject, null);
  assert.equal(view.camera.status().live, false);
  await view.tick();
  assert.equal(view.peers.length, 1);
});
