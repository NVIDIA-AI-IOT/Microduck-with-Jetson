// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const assert = require('node:assert/strict');
const {test} = require('node:test');
const {createCameraViews, localViewportURL} = require('../../static/live/views.js');

class Element extends EventTarget {
  hidden = false;
  children = [];
  attributes = new Map();
  classList = {toggle: (name, value) => this.attributes.set(name, value)};
  replaceChildren(...children) {this.children = children;}
  removeAttribute(key) {delete this[key];}
}
const wait = () => new Promise(resolve => setImmediate(resolve));
function deferred() {
  let resolve, reject;
  const promise = new Promise((a, b) => {resolve = a; reject = b;});
  return {promise, resolve, reject};
}
function harness() {
  const ids = ['camera-view','scene-controls','open-scene','scene-feed','camera-feed','scene-empty','camera-empty','fit-view','live-badge'];
  const elements = new Map(ids.map(id => [id, new Element()]));
  const section = new Element(), calls = [], requests = [], visible = [], revoked = [], created = [], timers = new Map();
  let clock = 0, nextTimer = 0, heldPost, heldFrame;
  const doc = {hidden: false, createElement: () => new Element(),
    getElementById: id => elements.get(id), querySelector: () => section};
  const frameResponse = () => ({ok: true, blob: async () => ({type: 'image/jpeg', size: 10})});
  const controller = createCameraViews({document: doc, camera: () => ({setVisible: value => visible.push(value)}),
    post: async (...args) => {calls.push(args); if(heldPost){const held = heldPost; heldPost = null; await held.promise;}},
    fetchImpl: async (...args) => {requests.push(args); if(heldFrame){const held = heldFrame; heldFrame = null; return held.promise;} return frameResponse();},
    urls: {createObjectURL() {const value = 'blob:test-'+created.length; created.push(value); return value;}, revokeObjectURL(value) {revoked.push(value);}},
    now: () => clock, setTimer(callback, delay) {timers.set(++nextTimer, {callback, delay}); return nextTimer;},
    clearTimer(id) {timers.delete(id);},
  });
  return {controller, elements, section, calls, requests, visible, revoked, created, timers, doc,
    frameResponse, el: id => elements.get(id),
    holdPost() {heldPost = deferred(); return heldPost;},
    holdFrame() {heldFrame = deferred(); return heldFrame;},
    advance(ms) {clock += ms;}, loaded() {elements.get('scene-feed').onload?.();}};
}
function metadata(overrides = {}) {
  return {schema: 'microduck.connection.v1', robot: {id: 'sim-duck-a', mode: 'simulation', connected: true},
    cameras: [{id: 'robot', label: 'Robot POV', kind: 'robot_pov', agent_input: true},
      {id: 'perspective', label: 'Perspective', kind: 'spectator', agent_input: false},
      {id: 'front', label: 'Front', kind: 'spectator', agent_input: false}],
    agent_camera_id: 'robot', viewport_url: 'http://127.0.0.1:8877/?token=example', ...overrides};
}

test('camera choices come from discovery and display views never mutate the POV source', async () => {
  const h = harness(), descriptor = metadata();
  h.controller.update(descriptor);
  assert.deepEqual(h.el('camera-view').children.map(x => x.value), ['robot','perspective','front']);
  assert.equal(h.controller.selectedId, 'robot');
  assert.equal(h.controller.isSpectator, false);
  assert.equal(h.calls.length, 0);
  await h.controller.select('front');
  assert.equal(h.el('scene-feed').hidden, true, 'An undecoded scene image must stay hidden');
  h.loaded();
  assert.equal(h.el('scene-feed').hidden, false);
  assert.deepEqual(h.calls, [['/api/sim-view', {view: 'front'}]]);
  assert.equal(h.requests[0][0], '/api/sim-frame');
  assert.equal(h.controller.isSpectator, true);
  assert.equal(h.visible.at(-1), false);
  assert.equal(descriptor.agent_camera_id, 'robot');
  assert.equal(h.el('scene-empty').hidden, true);
  await h.controller.select('robot');
  assert.equal(h.visible.at(-1), true);
  assert.equal(h.el('scene-feed').hidden, true);
  assert.equal(h.calls.length, 1, 'Robot POV does not select an external scene camera');
  assert.deepEqual(h.revoked, h.created);
  assert.equal(h.timers.size, 0);
  h.controller.destroy();
});

test('stable metadata retains selection; removing that capability clears it and the frame', async () => {
  const h = harness();
  h.controller.update(metadata());
  await h.controller.select('front'); h.loaded();
  h.controller.update(metadata());
  assert.equal(h.controller.selectedId, 'front');
  assert.equal(h.calls.length, 1);
  h.controller.update(metadata({cameras: metadata().cameras.slice(0,2)}));
  assert.equal(h.controller.selectedId, 'robot');
  assert.equal(h.controller.isSpectator, false);
  assert.equal(h.el('scene-feed').src, undefined);
  assert.deepEqual(h.revoked, h.created);
  h.controller.destroy();
});

test('late frame responses cannot appear after switching back to robot POV', async () => {
  const h = harness();
  h.controller.update(metadata());
  const held = h.holdFrame();
  const selecting = h.controller.select('perspective');
  await wait();
  assert.equal(h.requests.length, 1);
  await h.controller.select('robot');
  assert.equal(h.requests[0][1].signal.aborted, true);
  held.resolve(h.frameResponse()); await selecting;
  assert.equal(h.el('scene-feed').src, undefined);
  assert.equal(h.created.length, 0);
  assert.equal(h.timers.size, 0);
  h.controller.destroy();
});

test('physical identity and missing discovery remove simulator views and stale frames', async () => {
  const h = harness();
  h.controller.update(metadata());
  await h.controller.select('perspective'); h.loaded();
  h.controller.update(metadata({robot: {id: 'real-duck-b', mode: 'physical', connected: true}}));
  assert.deepEqual(h.el('camera-view').children.map(x => x.value), ['robot']);
  assert.equal(h.el('scene-controls').hidden, true);
  assert.equal(h.el('open-scene').href, undefined);
  assert.equal(h.controller.selectedId, 'robot');
  assert.equal(h.el('scene-feed').src, undefined);
  h.controller.update(null);
  assert.equal(h.el('camera-view').children.length, 0);
  assert.equal(h.controller.isSpectator, false);
  h.controller.destroy();
});

test('identity changes reset to POV even when both robots advertise identical view names', async () => {
  const h = harness();
  h.controller.update(metadata());
  await h.controller.select('front'); h.loaded();
  h.controller.update(metadata({robot: {id: 'sim-duck-b', mode: 'simulation', connected: true}}));
  assert.equal(h.controller.selectedId, 'robot');
  assert.equal(h.calls.length, 1);
  assert.equal(h.el('scene-feed').src, undefined);
  h.controller.destroy();
});

test('rapid choices serialize selection requests and only load the latest requested view', async () => {
  const h = harness();
  h.controller.update(metadata());
  const held = h.holdPost();
  const first = h.controller.select('perspective'); await wait();
  const second = h.controller.select('front'); await wait();
  assert.equal(h.calls.length, 1);
  held.resolve(); await Promise.all([first, second]);
  assert.deepEqual(h.calls.map(call => call[1].view), ['perspective','front']);
  assert.equal(h.requests.length, 1);
  assert.equal(h.controller.selectedId, 'front');
  h.loaded(); h.controller.destroy();
});

test('disconnect aborts pending decode and old image callbacks cannot hide the empty state', async () => {
  const h = harness();
  h.controller.update(metadata());
  await h.controller.select('perspective');
  const lateLoad = h.el('scene-feed').onload;
  h.controller.disconnect(); lateLoad();
  assert.equal(h.controller.isSpectator, false);
  assert.equal(h.el('scene-feed').src, undefined);
  assert.deepEqual(h.revoked, h.created);
  assert.equal(h.timers.size, 0);
  h.controller.destroy();
});

test('timed-out frames are aborted, back off, and never overlap requests', async () => {
  const h = harness();
  h.controller.update(metadata());
  const held = h.holdFrame();
  const selecting = h.controller.select('perspective'); await wait();
  await h.controller.refresh(); assert.equal(h.requests.length, 1);
  [...h.timers.values()][0].callback();
  assert.equal(h.requests[0][1].signal.aborted, true);
  assert.match(h.el('scene-empty').textContent, /timed out/);
  assert.equal(h.el('scene-feed').hidden, true, 'A failed stream must not show a broken-image placeholder');
  await h.controller.refresh(); assert.equal(h.requests.length, 1);
  h.advance(2000);
  await h.controller.refresh(); assert.equal(h.requests.length, 2);
  h.loaded();
  assert.equal(h.el('scene-feed').hidden, false, 'A recovered decoded frame becomes visible');
  held.resolve(h.frameResponse()); await selecting;
  assert.equal(h.created.length, 1, 'The expired request cannot create a blob URL');
  h.controller.destroy(); assert.equal(h.timers.size, 0);
});

test('viewport links accept only the local HTTP viewer root without credentials', () => {
  assert.equal(localViewportURL('http://127.0.0.1:8877/?token=a'), 'http://127.0.0.1:8877/?token=a');
  for (const value of ['javascript:alert(1)', 'https://example.com/', 'http://127.0.0.1/',
    'http://name:pass@127.0.0.1:8877/', 'http://127.0.0.1:8877/redirect', '/api/sim-frame',
    'http://example.com:8877/', 'http://127.0.0.1:8877/#other']) assert.equal(localViewportURL(value), '');
  const h = harness();
  h.controller.update(metadata({viewport_url: 'javascript:alert(1)'}));
  assert.equal(h.el('open-scene').hidden, true);
  assert.equal(h.el('open-scene').href, undefined);
  h.controller.destroy();
});

test('HTTP provider POV uses same-origin frames without selecting a spectator or opening WebRTC', async () => {
  const h = harness();
  h.controller.update(metadata({instance_id:'provider-a',robot:{id:'physical-a',mode:'physical',connected:true},
    cameras:[{id:'robot',label:'Head camera',kind:'robot_pov',agent_input:true,transport:'provider_http',frame_url:'/api/provider/cameras/robot/frame'}]}));
  await h.controller.refresh(); await wait(); await h.controller.refresh();
  assert.equal(h.controller.usesImage,true);
  assert.equal(h.controller.isSpectator,false);
  assert.equal(h.visible.at(-1),false);
  assert.equal(h.calls.length,0);
  assert.equal(h.requests[0][0],'/api/provider/cameras/robot/frame');
  h.loaded(); assert.equal(h.el('scene-feed').hidden,false);
  h.controller.destroy();
});
test('provider restart clears an old frame even with identical robot identity',async()=>{
  const h=harness();const descriptor=metadata({instance_id:'first'});
  h.controller.update(descriptor);await h.controller.select('front');h.loaded();
  h.controller.update({...descriptor,instance_id:'second'});
  assert.equal(h.controller.selectedId,'robot');
  assert.equal(h.el('scene-feed').src,undefined);
  h.controller.destroy();
});

test('HTTP provider accepts custom camera IDs across the full API identifier contract', async () => {
  const h=harness(), custom='External_Camera-'+ 'X'.repeat(100);
  h.controller.update(metadata({instance_id:'custom-provider',cameras:[
    {id:'robot',label:'Robot POV',kind:'robot_pov',agent_input:true,transport:'provider_http',frame_url:'/api/provider/cameras/robot/frame'},
    {id:custom,label:'External camera',kind:'spectator',agent_input:false,transport:'provider_http',frame_url:`/api/provider/cameras/${custom}/frame`},
  ]}));
  assert.equal(h.el('camera-view').children[1].value,custom);
  await h.controller.select(custom);
  assert.deepEqual(h.calls.at(-1),['/api/provider/cameras/select',{camera_id:custom}]);
  assert.equal(h.requests.at(-1)[0],`/api/provider/cameras/${custom}/frame`);
  h.loaded();h.controller.destroy();
});

test('simple simulation choice opens Perspective; physical mode always starts on Robot POV', async () => {
  const h=harness();
  const cameras=metadata().cameras.map(c=>({...c,transport:'provider_http',frame_url:`/api/provider/cameras/${c.id}/frame`}));
  h.controller.update(metadata({cameras}));
  assert.equal(h.controller.selectedId,'perspective');
  await wait();
  assert.deepEqual(h.calls[0],['/api/provider/cameras/select',{camera_id:'perspective'}]);
  h.controller.update(metadata({cameras,robot:{id:'real-duck',mode:'physical',connected:true}}));
  assert.equal(h.controller.selectedId,'robot');
  h.controller.destroy();
});
