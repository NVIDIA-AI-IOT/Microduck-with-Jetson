// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Connection addresses and credentials are managed by the launcher, not this form.
const MODES = ['simulation', 'physical'];
export function createConnectionSettings({getState, post, onSwitching = () => {},
    fetchImpl = globalThis.fetch, reload = () => window.location.reload(),
    document = window.document, sleep = ms => new Promise(resolve => setTimeout(resolve, ms))}) {
  const $ = id => document.getElementById(id);
  const dialog = $('connection-dialog');
  let saved = null, selected = 'simulation', busy = false, switching = false, edited = false;
  function message(text, failed = false) {
    $('connection-message').textContent = text;
    $('connection-message').hidden = !text;
    $('connection-message').dataset.state = failed ? 'error' : 'ready';
  }
  function render() {
    const state = getState();
    for (const mode of MODES) {
      const option = saved?.choices?.find(item => item.mode === mode);
      const input = $('connection-' + mode);
      input.checked = selected === mode;
      input.disabled = busy || switching;
      $('connection-' + mode + '-state').textContent = !saved ? 'Checking connection…'
        : option?.current ? 'Current connection' : option?.available ? 'Configured'
        : mode === 'physical' ? 'No physical Microduck connected yet' : 'Isaac Sim is not connected yet';
    }
    const option = saved?.choices?.find(item => item.mode === selected);
    $('connect-backend').disabled = !!(busy || switching || state.posting || state.refreshing || !option?.available);
    $('connection-cancel').disabled = switching;
  }
  async function open() {
    edited = false; message(''); render();
    $('demo-options').open = false;
    dialog.showModal();
    $('connection-' + selected).focus();
    try {
      const response = await fetchImpl('/api/robot-connections', {cache:'no-store',signal:AbortSignal.timeout(5000)});
      if (!response.ok) throw new Error('Could not check the robot connections. Try again.');
      saved = await response.json();
      if (!edited && MODES.includes(saved.current_mode)) selected = saved.current_mode;
      render();
    } catch (error) {saved = null; message(error.message, true); render();}
  }
  $('connection-settings').addEventListener('click', open);
  $('open-robot-connection')?.addEventListener('click', open);
  for (const mode of MODES) $('connection-' + mode).addEventListener('change', () => {
    if (busy || switching) return;
    selected = mode; edited = true; message(''); render();
  });
  $('connection-cancel').addEventListener('click', () => dialog.close());
  dialog.addEventListener('cancel', event => {if(switching) event.preventDefault();});
  $('connection-form').addEventListener('submit', async event => {
    event.preventDefault();
    const option = saved?.choices?.find(item => item.mode === selected);
    if (busy || switching || getState().posting || getState().refreshing || !option?.available) return;
    const target = selected, previousRuntime = saved.runtime_id;
    busy = switching = true; render(); onSwitching(true);
    message('Connecting…');
    let accepted = false;
    try {
      const result = await post('/api/robot-connect', {mode:target});
      if (result.reconnecting !== true) throw new Error(result.error || 'Could not change the connection.');
      accepted = true;
      message('Connected. Refreshing your dashboard…');
      for (let attempt = 0; attempt < 60; attempt++) {
        await sleep(1000);
        try {
          const response = await fetchImpl('/api/robot-connections', {cache:'no-store',signal:AbortSignal.timeout(2000)});
          if (!response.ok) continue;
          const config = await response.json();
          if (!config.switching && config.current_mode === target && config.runtime_id !== previousRuntime) {reload(); return;}
        } catch {}
      }
      message('The connection is restarting. Refresh this page to check its status.', true);
    } catch (error) {message(error.message || 'Could not connect. Try again.', true);}
    finally {
      if (!accepted) {busy = switching = false; onSwitching(false); render();}
    }
  });
  return {
    update(data) {
      if (!dialog.open && MODES.includes(data.connection?.robot?.mode)) selected = data.connection.robot.mode;
      render();
    },
    disconnected() {render();},
    get isOpen() {return dialog.open;},
  };
}
