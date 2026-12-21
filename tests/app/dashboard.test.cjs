// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const path = require('node:path');
const {afterEach, beforeEach, test} = require('node:test');

const {activityModelNames, activityView, currentModelNames, displayMessage, renderActivity} = require('../../static/live/activity.js');
const {renderMetrics, renderTof, staleMetrics} = require('../../static/live/telemetry.js');

class Element extends EventTarget {
  dataset = {};
  classList = {toggle() {}, remove() {}};
  children = [];
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
}

beforeEach(() => {
  const html = readFileSync(path.join(__dirname, '../../static/live.html'), 'utf8');
  const elements = new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(match => [match[1], new Element()]));
  global.document = {createElement: () => new Element(), getElementById: id => elements.get(id)};
});
afterEach(() => { delete global.document; });

test('ToF grid distinguishes a measured distance, an empty zone, and an invalid reading', () => {
  const zones = Array.from({length: 64}, () => ({kind: 'no_target'}));
  zones[1] = {kind: 'range', distance_m: .15};
  zones[2] = {kind: 'unusable', distance_m: .001};
  renderTof({available: true, rows: 8, cols: 8, zones});
  const cells = document.getElementById('tof-grid').children;
  assert.equal(cells.length, 64);
  assert.equal(cells[0].dataset.kind, 'empty');
  assert.equal(cells[1].textContent, '15');
  assert.equal(cells[2].dataset.kind, 'invalid');
  assert.equal(document.getElementById('tof-nearest').textContent, 'Nearest · 15 cm');
  assert.equal(document.getElementById('tof-status').hidden, true);
  assert.equal(document.getElementById('tof-zone-readout').hidden, true);
  assert.match(document.getElementById('tof-grid').title, /1 valid · 62 no target · 1 invalid/);
  renderTof({available: false, error: 'Sensor unavailable'});
  assert.equal(document.getElementById('tof-status').hidden, false);
  assert.equal(document.getElementById('tof-status').textContent, 'Sensor unavailable');
});

test('forward-brake outline follows the corridor sent by the server', () => {
  const brake = {rows: 6, first_col: 2, last_col: 5, min_range_m: .12, max_range_m: 4, stop_distance_m: .2, max_age_s: .25};
  const zones = Array.from({length: 64}, () => ({kind: 'no_target'}));
  zones[3 * 8 + 4] = {kind: 'range', distance_m: .18};  // Inside the corridor.
  zones[7 * 8 + 4] = {kind: 'range', distance_m: .10};  // Floor row, outside it.
  renderTof({available: true, rows: 8, cols: 8, zones, receive_age_s: .1, forward_brake: brake}, true);
  const cells = document.getElementById('tof-grid').children;
  assert.match(cells[3 * 8 + 4].title, /Brake zone/);
  assert.doesNotMatch(cells[7 * 8 + 4].title, /Brake zone/);
  assert.equal(document.getElementById('tof-forward').textContent, 'Forward brake · stop range at 18 cm');
});

test('camera panel stops advertising live frame rate on disconnect', () => {
  renderMetrics({robot: {connected: true, camera_live: true, video: {width: 360, height: 640}, fps: 15}}, 'Nemotron');
  const stream = document.getElementById('stream-info');
  assert.equal(stream.textContent, '360 × 640 · 15 fps');
  staleMetrics();
  assert.equal(stream.textContent, 'Disconnected');
});

test('Jetson readings are distinct from robot health and clear when disconnected', () => {
  const text = id => document.getElementById(id).textContent;
  renderMetrics({
    robot: {connected: true, robot: {simulated: true}, health: {cpu_temp_c: 25}},
    host: {device_name: 'Jetson Orin Nano Super', is_jetson: true, cpu_percent: 12.4,
      gpu_percent: 0, temperature_c: 49.3, power_w: 5.4,
      memory: {total_mib: 7680, used_mib: 6144, available_mib: 1536, swap_used_mib: 1024}},
  }, 'Hermes');
  assert.equal(text('robot-name'), 'Microduck in Isaac Sim');
  assert.equal(text('device-name'), 'Jetson');
  assert.equal(document.getElementById('device-name').title, 'Jetson Orin Nano Super');
  assert.equal(text('host-metrics-label'), 'Jetson Orin Nano Super');
  assert.equal(text('host-cpu'), '12%');
  assert.equal(text('host-gpu'), '0%');
  assert.equal(text('host-memory'), '6.0 / 7.5 GiB');
  assert.equal(text('host-temperature'), '49.3°C');
  assert.equal(document.getElementById('host-gpu-metric').hidden, false);
  assert.equal(document.getElementById('jetson-mark').hidden, false);
  assert.equal(document.getElementById('host-mark').hidden, true);
  staleMetrics();
  for (const id of ['host-cpu', 'host-gpu', 'host-memory', 'host-temperature']) {
    assert.equal(text(id), '—');
    assert.equal(document.getElementById(id+'-metric').hidden, true);
  }
  assert.equal(document.getElementById('host-memory').title, '');
});

test('physical robot and non-Jetson host are labeled accurately with unavailable sensors', () => {
  renderMetrics({robot: {robot: {simulated: false}},
    host: {device_name: 'Backend host', is_jetson: false, gpu_percent: null}}, 'Hermes');
  assert.equal(document.getElementById('robot-name').textContent, 'Microduck');
  assert.equal(document.getElementById('host-metrics-label').textContent, 'Host');
  assert.equal(document.getElementById('device-name').textContent, 'Backend');
  for (const id of ['host-cpu', 'host-gpu', 'host-memory', 'host-temperature']) {
    assert.equal(document.getElementById(id).textContent, '—');
    assert.equal(document.getElementById(id+'-metric').hidden, true);
  }
});

test('simulation battery is labeled and physical readings require fresh health', () => {
  const robot = {connected: true, robot: {simulated: true}, health: {healthy: true, battery: {percent: 50}}};
  renderMetrics({robot});
  assert.equal(document.getElementById('battery').textContent, '50% (sim)');
  assert.match(document.getElementById('battery').title, /Nominal simulated battery/);
  assert.equal(document.getElementById('duck-temperature').textContent, 'N/A');
  assert.equal(document.getElementById('duck-device-name').textContent, 'Microduck · Sim');
  robot.robot.simulated = false;
  robot.health.battery.percent = 15;
  renderMetrics({robot});
  assert.equal(document.getElementById('battery').textContent, '15%');
  assert.equal(document.getElementById('battery').dataset.state, 'warn');
  assert.equal(document.getElementById('duck-device-name').textContent, 'Microduck');
  robot.control_transport = 'stock_direct_webrtc';
  robot.shared_control = {connected_channel: true};
  robot.health_fresh = false;
  renderMetrics({robot});
  assert.equal(document.getElementById('battery').textContent, '—');
  assert.equal(document.getElementById('robot-health').textContent, 'Waiting for health');
  staleMetrics();
  assert.equal(document.getElementById('robot-connection').textContent, 'Disconnected');
});

test('robot diagnostics show current posture, thermal state and control owner then clear on disconnect', () => {
  const robot = {connected: true, robot: {simulated: false}, health_fresh: true,
    health: {healthy: true, battery: {percent: 83}, cpu_temp_c: 48, cpu_throttle: {level: 1}},
    limits: {cpu_temperature_c: 70}, state: {policy: 'walk'},
    control_transport: 'stock_direct_webrtc',
    shared_control: {available: true, connected_channel: true, pad_connected: true, owner: 'hermes', control_priority: 'hermes'}};
  const text = id => document.getElementById(id).textContent;
  renderMetrics({robot});
  assert.equal(text('posture'), 'Standing');
  assert.equal(text('robot-health'), 'Healthy');
  assert.equal(text('battery'), '83%');
  assert.equal(text('duck-temperature'), '48°C');
  assert.equal(document.getElementById('duck-temperature').dataset.state, 'warn');
  assert.equal(text('gamepad-state'), 'Connected');
  assert.equal(text('shared-control-state'), 'Hermes Agent');
  robot.state.policy = 'sit';
  robot.shared_control.owner = 'idle';
  renderMetrics({robot});
  assert.equal(text('posture'), 'Sitting');
  assert.equal(text('shared-control-state'), 'Direct connection');
  robot.connected = false;
  renderMetrics({robot});
  assert.equal(text('battery'), '—');
  assert.equal(text('duck-temperature'), '—');
  staleMetrics();
  for (const id of ['battery','posture','robot-health','duck-temperature','gamepad-state','shared-control-state']) {
    assert.equal(text(id), '—');
    assert.equal(document.getElementById(id).title, '');
  }
});

test('Jetson identity follows the host and missing sensors are never displayed as zero', () => {
  for (const name of ['Jetson AGX Orin', 'Jetson AGX Thor', 'Jetson custom carrier']) {
    renderMetrics({host: {is_jetson: true, device_name: name, cpu_percent: 0, gpu_percent: null,
      temperature_c: null, memory: {used_mib: 8192, total_mib: 65536}}});
    assert.equal(document.getElementById('device-name').textContent, 'Jetson');
    assert.equal(document.getElementById('device-name').title, name);
    assert.equal(document.getElementById('host-metrics-label').textContent, name);
    assert.equal(document.getElementById('jetson-mark').hidden, true);
    assert.equal(document.getElementById('host-mark').hidden, false);
    assert.equal(document.getElementById('host-cpu').textContent, '0%');
    assert.equal(document.getElementById('host-cpu-metric').hidden, false);
    assert.equal(document.getElementById('host-gpu-metric').hidden, true);
    assert.equal(document.getElementById('host-temperature-metric').hidden, true);
    assert.equal(document.getElementById('host-memory').textContent, '8.0 / 64.0 GiB');
  }
});

test('active model labels follow the backend roles without brand assumptions', () => {
  const current = currentModelNames({model: 'old-alias', model_roles: {
    llm: {model: 'example/planner-v7'}, vlm: {model: 'example/camera-reader-v3'},
  }});
  assert.deepEqual(current, {llm: 'example/planner-v7', vlm: 'example/camera-reader-v3'});
  const view = {article: new Element(), message: {status: 'executing', text: ''},
    run: {tool_events: [{name: 'inspect_scene', arguments: {question: 'What is ahead?'}}]}};
  activityView(view, () => {});
  renderActivity(view, 'Hermes Agent', current);
  assert.match(view.activity.planner.children[1].textContent, /example\/planner-v7/);
  assert.equal(view.activity.controller.children[0].textContent, 'example/camera-reader-v3 is inspecting the scene');
  assert.deepEqual(currentModelNames(), {llm: 'Language model', vlm: 'Vision model'});
});

test('saved activity uses recorded models and does not borrow today’s model names', () => {
  const current = {llm: 'new/planner', vlm: 'new/vision'};
  const view = {article: new Element(), message: {status: 'complete', text: 'A green cube.'}, run: {
    reply_source: 'model', model_roles: {llm: {model: 'previous/planner'}, vlm: {model: 'previous/vision-alias'}},
    tool_events: [{name: 'inspect_scene', arguments: {}, result: {model: 'previous/vision', answer: 'A green cube.'}}],
  }};
  activityView(view, () => {});
  renderActivity(view, 'Hermes Agent', current);
  assert.match(view.activity.source.textContent, /previous\/planner/);
  assert.equal(view.activity.controller.children[0].textContent, 'previous/vision answered');
  delete view.run.model_roles;
  assert.deepEqual(activityModelNames(view, current), {llm: 'Language model', vlm: 'previous/vision'});
  delete view.run.tool_events[0].result;
  assert.deepEqual(activityModelNames(view, current), {llm: 'Language model', vlm: 'Vision model'});
});

test('vision activity shows the recorded tool answer separately from the agent paraphrase', () => {
  const raw='A green cube is positioned directly ahead.',reply='I see a green cube right ahead!';
  const view={article:new Element(),message:{status:'complete',text:reply},run:{
    response:reply,hermes:{ok:true,response:reply},
    result:{answer:raw,model:'saved/vision'},
    tool_events:[{name:'inspect_scene',arguments:{question:'What is ahead?'},result:{ok:true,answer:raw}}],
  }};
  activityView(view,()=>{});renderActivity(view,'Hermes Agent',{vlm:'different/current-model'});
  assert.equal(view.activity.controller.children[0].textContent,'saved/vision answered');
  assert.equal(view.activity.controller.children[1].textContent,raw);
  assert.equal(displayMessage(view.message,'Hermes Agent').text,reply);
  assert.equal(view.activity.source.textContent,'Reply source · Hermes Agent');
  assert.equal(JSON.parse(view.activity.result.pre.textContent)[0].result.answer,raw);
  view.run.action_results=[{response:'A previous movement finished.'}];
  renderActivity(view,'Hermes Agent');
  assert.equal(view.activity.controller.children[1].textContent,raw);

  // A later inspection must not inherit the earlier answer or its model label.
  view.run.tool_events.push({name:'inspect_scene',arguments:{},result:{ok:true,answer:'A blue ball.'}});
  renderActivity(view,'Hermes Agent');
  assert.equal(view.activity.controller.children[1].textContent,'A blue ball.');
  assert.equal(view.activity.controller.children[0].textContent,'Vision model answered');
  view.run.tool_events.at(-1).result={ok:false,error:'No current camera frame.'};
  renderActivity(view,'Hermes Agent');
  assert.equal(view.activity.controller.children[0].textContent,'Vision inspection failed');
  assert.equal(view.activity.controller.children[1].textContent,'No current camera frame.');
  assert.equal(view.activity.controller.dataset.state,'failed');
  delete view.run.tool_events.at(-1).result;
  renderActivity(view,'Hermes Agent');
  assert.equal(view.activity.controller.children[1].textContent,'No raw vision answer was recorded for this call.');
});

test('activity dropdown exposes the recorded tool outcome and reply source', () => {
  const turn = {target_degrees: 20, turn_feedback: {heading_change_deg: -19.75},
                angle_target_reached: true, stop_verified: true};
  const event = {
    name: 'robot_sequence',
    arguments: {actions: [{action: 'turn_right', angle_text: '20 degrees'}]},
    result: {ok: true, actions: [{action: 'turn_right', result: turn}]},
  };
  const view = {
    article: new Element(),
    message: {status: 'complete', text: 'A little turn to the right!'},
    run: {reply_source: 'model', tool_events: [event]},
  };
  let loaded = false;
  activityView(view, () => { loaded = true; });
  renderActivity(view, 'Nemotron');
  const {details, result, source} = view.activity;
  assert.equal(loaded, false);
  details.open = true;
  details.dispatchEvent(new Event('toggle'));
  assert.equal(loaded, true);
  assert.deepEqual(JSON.parse(result.pre.textContent), [event]);
  assert.equal(displayMessage(view.message, 'Nemotron').text, 'A little turn to the right!');
  assert.match(source.textContent, /Nemotron.*recorded results/);

  const error = 'Robot is too warm (75°C >= 70°C app limit)';
  view.message = {status: 'failed', text: 'Oh, I couldn’t move just now.', error};
  view.run = {};
  renderActivity(view, 'Nemotron');
  assert.deepEqual(displayMessage(view.message, 'Nemotron'), {
    text: 'I’m a bit warm. I need to cool down.', blocked: true,
  });
  assert.equal(view.activity.failure.pre.textContent, error);
});

test('discovery identifies the robot while telemetry still comes from its status snapshot', () => {
  const data = {connection:{schema:'microduck.connection.v1',robot:{id:'duck-42',name:'Lab duck',mode:'physical'}},
    robot:{connected:true,health:{battery:{percent:73},healthy:true},robot:{simulated:false},
      state:{policy:'sit'},camera_live:true,video:{width:640,height:360},fps:15}};
  renderMetrics(data);
  assert.equal(document.getElementById('robot-name').textContent,'Lab duck · Physical');
  assert.equal(document.getElementById('robot-name').title,'duck-42');
  assert.equal(document.getElementById('duck-device-name').textContent,'Lab duck');
  assert.equal(document.getElementById('battery').textContent,'73%');
  assert.equal(document.getElementById('posture').textContent,'Sitting');
  data.connection.robot = {id:'sim-duck-a',name:'Microduck',mode:'simulation'};
  delete data.robot.robot.simulated; // Older browser bridges omit this flag.
  renderMetrics(data);
  assert.equal(document.getElementById('robot-name').textContent,'Microduck · Simulation');
  assert.equal(document.getElementById('battery').textContent,'73% (sim)');
});

test('disconnected robot never leaves old ToF measurements visible', () => {
  renderMetrics({robot:{connected:false,tof:{available:true,rows:8,cols:8,
    zones:Array.from({length:64},()=>({kind:'range',distance_m:1}))}}});
  assert.equal(document.getElementById('tof-grid').hidden,true);
  assert.match(document.getElementById('tof-status').textContent,/disconnected/);
});
