// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Display-only cameras. Robot capture, telemetry and control stay on the backend.
export function localViewportURL(value) {
  if (typeof value !== 'string') return '';
  try {
    const url = new URL(value);
    if (url.protocol !== 'http:' || !['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname)
        || !url.port || url.username || url.password || url.pathname !== '/' || url.hash) return '';
    return url.href;
  } catch { return ''; }
}

function cameraMetadata(connection) {
  if (connection?.schema !== 'microduck.connection.v1') return {identity: '', connected: false, cameras: [], viewport: ''};
  const robot = connection.robot || {}, seen = new Set();
  const cameras = (Array.isArray(connection.cameras) ? connection.cameras : []).filter(view => {
    if (!view || typeof view.id !== 'string' || !/^[A-Za-z0-9_-]{1,128}$/.test(view.id)
        || typeof view.label !== 'string' || !view.label.trim() || seen.has(view.id)) return false;
    const supported = view.kind === 'robot_pov' && view.id === 'robot'
      || view.kind === 'spectator' && view.id !== 'robot' && (robot.mode === 'simulation' || view.transport === 'provider_http') && view.agent_input !== true;
    if (supported) seen.add(view.id);
    return supported;
  }).map(({id, label, kind, transport, frame_url}) => ({id, label, kind,
    // Proxy only through a known same-origin route; never load provider URLs.
    frameUrl: transport === 'provider_http' && frame_url === `/api/provider/cameras/${id}/frame` ? frame_url : '',
    provider: transport === 'provider_http'}));
  return {identity: JSON.stringify([robot.id || '', robot.mode || 'unknown', connection.instance_id || '']),
    mode: robot.mode, connected: robot.connected === true, cameras,
    viewport: cameras.some(view => view.kind === 'spectator') ? localViewportURL(connection.viewport_url) : ''};
}

export function createCameraViews({post, fetchImpl = globalThis.fetch,
  document: doc = globalThis.document, camera = () => globalThis.window?.DuckCamera,
  onChange = () => {}, urls = globalThis.URL, now = () => Date.now(),
  setTimer = globalThis.setTimeout, clearTimer = globalThis.clearTimeout} = {}) {
  const $ = id => doc.getElementById(id);
  const picker = $('camera-view'), image = $('scene-feed'), placeholder = $('scene-empty');
  let metadata = cameraMetadata(null), selected = 'robot', revision = 0, disposed = false;
  let ready = false, selecting = false, selectionQueue = Promise.resolve();
  let frame = null, displayedURL = '', retryAt = 0, failures = 0;
  const currentView = () => metadata.cameras.find(view => view.id === selected);
  const initialView = () => metadata.mode === 'simulation'
    ? metadata.cameras.find(view => view.provider && view.id === 'perspective')?.id || 'robot' : 'robot';
  const spectator = () => currentView()?.kind === 'spectator';
  const usesImage = () => spectator() || !!currentView()?.frameUrl;
  const current = stamp => !disposed && stamp === revision && usesImage() && metadata.connected;

  function clearFrame() {
    const pending = frame;
    frame = null;
    if (pending) {
      clearTimer(pending.timer);
      pending.abort.abort();
      if (pending.url) urls.revokeObjectURL(pending.url);
    }
    image.onload = image.onerror = null;
    image.removeAttribute('src');
    image.hidden = true;
    if (displayedURL) urls.revokeObjectURL(displayedURL);
    displayedURL = '';
  }
  function invalidate() {
    revision++;
    ready = selecting = false;
    retryAt = failures = 0;
    clearFrame();
  }
  function render() {
    const external = usesImage();
    picker.value = selected;
    doc.querySelector('.camera').classList.toggle('scene-mode', external);
    image.hidden = !external || !displayedURL;
    $('camera-feed').hidden = external;
    $('fit-view').hidden = external;
    $('live-badge').hidden = external;
    if (external) $('camera-empty').hidden = true;
    placeholder.hidden = !external || !!displayedURL;
    if (external && !displayedURL) placeholder.textContent = metadata.connected ? 'Connecting to the camera…' : 'Waiting for the robot connection…';
    camera()?.setVisible(!external);
    onChange({id: selected, isSpectator: spectator(), usesImage: external});
  }
  function failure(message) {
    clearFrame();
    failures++;
    retryAt = now() + Math.min(10000, 1000 * 2 ** Math.min(failures, 4));
    placeholder.textContent = message;
    placeholder.hidden = false;
  }
  function queueSelection() {
    const stamp = revision, view = selected;
    if (!current(stamp)) return Promise.resolve(false);
    selecting = true;
    // A late POST must finish before the next selection. Aborting HTTP alone
    // would not prevent the server from applying that older camera choice.
    selectionQueue = selectionQueue.catch(() => {}).then(async () => {
      if (!current(stamp) || selected !== view) return false;
      try {
        if (currentView()?.provider) {
          if (spectator()) await post('/api/provider/cameras/select', {camera_id: view});
        } else await post('/api/sim-view', {view});
        if (!current(stamp) || selected !== view) return false;
        ready = true;
        retryAt = failures = 0;
        return true;
      } catch {
        if (current(stamp)) failure('Camera unavailable. Reconnecting…');
        return false;
      } finally {
        if (stamp === revision) selecting = false;
      }
    });
    return selectionQueue;
  }
  async function select(id) {
    if (disposed) return false;
    const next = metadata.cameras.find(view => view.id === id);
    if (!next) return false;
    selected = next.id;
    invalidate();
    render();
    if (usesImage() && metadata.connected) {
      const accepted = await queueSelection();
      if (accepted) await refresh();
      return accepted;
    }
    return true;
  }
  function update(connection) {
    if (disposed) return;
    const next = cameraMetadata(connection);
    const identityChanged = next.identity !== metadata.identity;
    const connectionChanged = next.connected !== metadata.connected;
    const viewportChanged = next.viewport !== metadata.viewport;
    const choicesChanged = JSON.stringify(next.cameras) !== JSON.stringify(metadata.cameras);
    const selectionLost = !!currentView() && !next.cameras.some(view => view.id === selected && view.kind === currentView().kind);
    metadata = next;
    if (choicesChanged) {
      picker.replaceChildren(...metadata.cameras.map(view => {
        const option = doc.createElement('option');
        option.value = view.id;
        option.textContent = view.label;
        return option;
      }));
    }
    $('scene-controls').hidden = metadata.cameras.length < 2 && !metadata.viewport;
    picker.hidden = metadata.cameras.length < 2;
    const link = $('open-scene');
    link.hidden = !metadata.viewport;
    if (metadata.viewport) link.href = metadata.viewport;
    else link.removeAttribute('href');
    if (identityChanged || !currentView()) selected = initialView();
    if (identityChanged || connectionChanged || viewportChanged || selectionLost) {
      invalidate();
      render();
      if (usesImage() && metadata.connected) void queueSelection();
    } else if (choicesChanged) render();
  }
  async function refresh() {
    if (!current(revision) || doc.hidden || frame || now() < retryAt) return;
    if (!ready) {
      if (!selecting) await queueSelection();
      return;
    }
    const pending = {stamp: revision, abort: new AbortController(), url: '', timer: null};
    frame = pending;
    const ownsFrame = () => frame === pending && current(pending.stamp);
    const failed = message => { if (ownsFrame()) failure(message); };
    pending.timer = setTimer(() => failed('Camera timed out. Reconnecting…'), 10000);
    try {
      const response = await fetchImpl(currentView()?.frameUrl || '/api/sim-frame', {cache: 'no-store', signal: pending.abort.signal});
      if (!ownsFrame()) return;
      if (!response.ok) throw new Error('Camera unavailable');
      const blob = await response.blob();
      if (!ownsFrame()) return;
      if (!blob.size || !/^image\/(jpeg|png|webp)$/.test(blob.type)) throw new Error('Invalid camera frame');
      pending.url = urls.createObjectURL(blob);
      clearTimer(pending.timer);
      pending.timer = setTimer(() => failed('Camera frame did not load. Reconnecting…'), 3000);
      image.onload = () => {
        if (!ownsFrame()) return;
        clearTimer(pending.timer);
        if (displayedURL) urls.revokeObjectURL(displayedURL);
        displayedURL = pending.url;
        pending.url = '';
        frame = null;
        image.onload = image.onerror = null;
        image.hidden = false;
        placeholder.hidden = true;
        retryAt = failures = 0;
      };
      image.onerror = () => failed('Camera frame did not load. Reconnecting…');
      image.src = pending.url;
    } catch {
      failed('Camera unavailable. Reconnecting…');
    }
  }
  async function reload() {
    if (disposed) return false;
    invalidate();
    render();
    if (usesImage() && metadata.connected) {
      const accepted = await queueSelection();
      if (accepted) await refresh();
      return accepted;
    }
    return true;
  }
  const changed = () => { void select(picker.value); };
  picker.addEventListener('change', changed);
  render();
  return {
    update, select, refresh, reload,
    disconnect() { update(null); },
    destroy() { disposed = true; invalidate(); picker.removeEventListener('change', changed); },
    get isSpectator() { return spectator(); },
    get usesImage() { return usesImage(); },
    get selectedId() { return selected; },
  };
}
