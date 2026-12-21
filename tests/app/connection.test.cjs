// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {createConnectionSettings} = require('../../static/live/connection.js');
function harness({fail=false,physical=true}={}) {
  const nodes=new Map(),calls=[],events=[];
  const document={getElementById(id){if(!nodes.has(id)) nodes.set(id,{dataset:{},handlers:{},value:'',
    addEventListener(name,fn){this.handlers[name]=fn;},showModal(){this.open=true;},close(){this.open=false;},focus(){}});
    return nodes.get(id);}};
  let changed=false;
  const settings=createConnectionSettings({document,getState:()=>({}),
    onSwitching:value=>events.push(value),reload:()=>events.push('reload-same-page'),sleep:async()=>{},
    fetchImpl:async path=>{calls.push(['GET',path]);return {ok:true,json:async()=>({
      current_mode:changed?'physical':'simulation',runtime_id:changed?'new':'old',switching:false,
      choices:[{mode:'simulation',available:true,current:!changed},{mode:'physical',available:physical,current:changed}],
    })};},
    post:async(path,body)=>{calls.push([path,body]);if(fail)throw new Error('Robot Stop not confirmed');changed=true;return {reconnecting:true};}});
  return {settings,events,calls,el:id=>document.getElementById(id)};
}
test('opening the two choices is read-only and selects the current mode',async()=>{
  const h=harness();await h.el('open-robot-connection').handlers.click();
  assert.deepEqual(h.calls,[['GET','/api/robot-connections']]);
  assert.equal(h.el('connection-simulation').checked,true);
  assert.equal(h.el('connection-physical').checked,false);
  assert.equal(h.el('connection-simulation-state').textContent,'Current connection');
});
test('switching sends only the chosen mode and reloads the same page after restart',async()=>{
  const h=harness();await h.el('open-robot-connection').handlers.click();
  h.el('connection-physical').handlers.change();
  await h.el('connection-form').handlers.submit({preventDefault(){}});
  assert.deepEqual(h.calls[1],['/api/robot-connect',{mode:'physical'}]);
  assert.deepEqual(h.events,[true,'reload-same-page']);
  assert.equal(h.el('connect-backend').disabled,true);
});
test('unconfigured physical duck is explicit and cannot trigger a connection switch',async()=>{
  const h=harness({physical:false});await h.el('open-robot-connection').handlers.click();
  h.el('connection-physical').handlers.change();
  assert.equal(h.el('connect-backend').disabled,true);
  assert.match(h.el('connection-physical-state').textContent,/No physical Microduck connected/);
  await h.el('connection-form').handlers.submit({preventDefault(){}});
  assert.equal(h.calls.length,1);assert.deepEqual(h.events,[]);
});
test('failed Stop leaves the current page and unlocks the two choices',async()=>{
  const h=harness({fail:true});await h.el('open-robot-connection').handlers.click();
  h.el('connection-physical').handlers.change();
  await h.el('connection-form').handlers.submit({preventDefault(){}});
  assert.deepEqual(h.events,[true,false]);
  assert.equal(h.el('connection-cancel').disabled,false);
  assert.equal(h.el('connection-message').dataset.state,'error');
});
