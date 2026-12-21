# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Switch Pollen's live follow settings: the simulator's robotd.toml, or a physical duck's over SSH."""
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import threading
import time
import tempfile
import tomllib

from ..config import PHYSICAL_NAVIGATION, SIMULATION, control_transport
from ..perception.approach_geometry import upright_ray


class DuckConfig:
    """A physical duck's per-robot robotd settings, which robotd re-reads live, edited over SSH."""

    path = '/var/lib/robot/robotd.toml'
    # robotd's [follow] socket when the setting is absent.
    media_socket = '/run/mediad/media.sock'

    def __init__(self, destination):
        if destination.startswith('-'):
            raise ValueError('DUCK_ROBOT_SSH must be an SSH destination')
        self.destination = destination
        # Reuse one connection so each settings change costs a round trip, not a login.
        self.options = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', '-o', 'ControlMaster=auto',
                        '-o', f'ControlPath={tempfile.gettempdir()}/duck-ssh-{os.getuid()}-%C',
                        '-o', 'ControlPersist=120']

    def ssh(self, command, *, text=None, check=True):
        result = subprocess.run(['ssh', *self.options, self.destination, command], input=text,
                                capture_output=True, text=True, timeout=15)
        if check and result.returncode:
            raise RuntimeError(f'SSH to the duck failed: {result.stderr.strip()[-300:]}')
        return result

    def read_text(self):
        return self.ssh(f"sudo -n sh -c 'test ! -e {self.path} || cat {self.path}'").stdout

    def write_text(self, text):
        # Replace atomically, as robotctl configure does, so robotd never reads a partial file.
        self.ssh(f"sudo -n sh -c 'umask 022 && cat > {self.path}.duck-app && mv {self.path}.duck-app {self.path}'", text=text)

    @contextmanager
    def forward(self, local):
        """Expose the local detection socket on the duck, where robotd can open it."""
        remote = f'/tmp/duck-app-targets-{secrets.token_hex(8)}.sock'
        tunnel = subprocess.Popen(
            ['ssh', *self.options, '-N', '-o', 'ExitOnForwardFailure=yes', '-R', f'{remote}:{local}', self.destination],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 10
            while self.ssh(f'test -S {remote}', check=False).returncode:
                if tunnel.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('Could not forward target detections to the duck')
                time.sleep(.2)
            yield remote
        finally:
            tunnel.terminate()
            try:
                tunnel.wait(5)
            except subprocess.TimeoutExpired:
                tunnel.kill()
            self.ssh(f'rm -f {remote}', check=False)


def follow_config():
    runtime = os.environ.get('DUCK_SIM_RUNTIME')
    if SIMULATION and runtime and control_transport() == 'stock_direct':
        path = Path(runtime) / 'robotd.toml'
        if path.is_file():
            return path
    destination = os.environ.get('DUCK_ROBOT_SSH')
    if PHYSICAL_NAVIGATION and destination:
        return DuckConfig(destination)
    return None


def set_follow(path, enabled, *, detection_socket=None, track_head=None):
    """Replace the generated config atomically so robotd never reads a partial file."""
    original = path.read_text()
    settings = tomllib.loads(original).get('follow', {})
    was_enabled = settings.get('enabled', False)
    target = 'person' if enabled else settings.get('target', 'person')
    if enabled and was_enabled and settings.get('target') != target:
        raise RuntimeError('Stop following the current target before switching to a person')
    if (was_enabled == enabled and settings.get('target', 'person') == target
            and (detection_socket is None or settings.get('socket') == detection_socket)
            and (track_head is None or settings.get('head', True) == track_head)):
        return was_enabled
    fields = {'enabled': json.dumps(enabled), 'target': json.dumps(target)}
    if track_head is not None:
        fields['head'] = json.dumps(track_head)
    if detection_socket is not None:
        fields['socket'] = json.dumps(detection_socket)
    elif 'socket' not in settings and not isinstance(path, DuckConfig):
        # The simulator template carries only follower tuning; robotd needs the frame socket too.
        fields['socket'] = json.dumps('/runtime/frame.sock')
    header = re.search(r'(?m)^\[follow\][ \t]*(?:#[^\n]*)?\n', original)
    if header:
        remainder = original[header.end():]
        next_section = re.search(r'(?m)^[ \t]*\[', remainder)
        end = next_section.start() if next_section else len(remainder)
        section = remainder[:end]
        for key, value in fields.items():
            section, replaced = re.subn(
                rf'(?m)^[ \t]*{key}[ \t]*=[^\n]*', lambda _: f'{key} = {value}', section)
            if not replaced:
                section = f'{key} = {value}\n' + section
        updated = original[:header.end()] + section + remainder[end:]
    else:
        updated = original.rstrip() + '\n\n[follow]\n' + ''.join(f'{key} = {value}\n' for key, value in fields.items())
    tomllib.loads(updated)
    if isinstance(path, DuckConfig):
        path.write_text(updated)
        return was_enabled
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(updated)
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return was_enabled


def detection_packet(view, image, elapsed):
    width, height = image['width'], image['height']
    objects = []
    if view.get('bbox'):
        left, top, right, bottom = view['bbox']
        center = (left + right) / 2
        objects.append({
            'label': 'person', 'score': 1.,  # Class selected by the stock follower.
            'box_px': [left * width, top * height, right * width, bottom * height],
            'ray': upright_ray((center, (top + bottom) / 2), image),
            'foot_ray': upright_ray((center, bottom), image), 'clipped': bottom * height >= height - 2,
        })
    return {'frame': [width, height], 'objects': objects, 'hz': 1 / max(.001, elapsed),
            'took_ms': elapsed * 1000}


@contextmanager
def object_detection_stream(config, image, *, track_head=None):
    """Serve robotd's detection subscription. An old box is never replayed as a new observation."""
    settings = tomllib.loads(config.read_text()).get('follow', {})
    if settings.get('enabled'):
        raise RuntimeError('Stop the active follower before approaching another target')
    duck = isinstance(config, DuckConfig)
    original_socket = settings.get('socket', config.media_socket if duck else '/runtime/frame.sock')
    empty = detection_packet({}, image, .2)
    pending = []
    lock = threading.Condition()
    done = threading.Event()

    def publish(packet, observed_at):
        with lock:
            pending[:] = [(packet, observed_at)]
            lock.notify()

    def serve():
        while not done.is_set():
            try:
                peer, _ = server.accept()
            except TimeoutError:
                continue
            with peer:
                peer.settimeout(.5)
                try:
                    with peer.makefile('rb') as reader:
                        request = json.loads(reader.readline(4096))
                    if request.get('method') != 'media.detect':
                        continue

                    def send(message):
                        peer.sendall((json.dumps({'jsonrpc': '2.0', **message}) + '\n').encode())
                    send({'id': request['id'], 'result': None})
                    while not done.is_set():
                        with lock:
                            lock.wait_for(lambda: pending or done.is_set(), timeout=.6)
                            packet, stamp = pending.pop() if pending else (empty, 0.)
                        send({'method': 'media.detected',
                              'params': packet if time.monotonic() - stamp < 1.5 else empty})
                except (OSError, ValueError, KeyError):
                    continue

    with tempfile.TemporaryDirectory(dir=None if duck else config.parent, prefix='targets-') as folder:
        path = Path(folder) / 'detect.sock'
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(path))
            server.listen(1)
            server.settimeout(.2)
            thread = threading.Thread(target=serve)
            thread.start()
            # robotd opens the socket at the path it sees: the forwarded one on a duck, or the
            # runtime folder's mount in the simulator.
            exposed = (config.forward(path) if duck
                       else nullcontext(str(Path(original_socket).parent / path.parent.name / path.name)))
            try:
                with exposed as remote:
                    set_follow(config, False, detection_socket=remote, track_head=track_head)
                    try:
                        yield publish
                    finally:
                        set_follow(config, False, detection_socket=original_socket,
                                   track_head=settings.get('head', True) if track_head is not None else None)
            finally:
                done.set()
                with lock:
                    lock.notify_all()
                thread.join()
