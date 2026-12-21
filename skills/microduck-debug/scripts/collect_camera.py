#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only camera triage on a MicroDuck; stdlib only, no restart or I2C writes.

May run over SSH stdin. Do not collect all configuration/environment/journal:
those can contain network credentials or unrelated user data.
"""
import json
from pathlib import Path
import re
import subprocess


def command(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=8)
        return {"exit_code": result.returncode, "stdout": result.stdout,
                "stderr": result.stderr[-1500:]}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}


def read(path):
    try:
        return Path(path).read_text().strip().replace("\x00", " ")
    except OSError:
        return None


def collect():
    report = {"kind": "read_only_camera_diagnostic", "hostname": read('/etc/hostname'),
              "boot_id": read('/proc/sys/kernel/random/boot_id'),
              "version": command(['robotctl', 'version']),
              "health": command(['robotctl', 'health', '--json']),
              "media_service": command(['systemctl', 'show', 'mediad', '--property=ActiveState,SubState,MainPID,ExecMainStartTimestamp'])}
    # Read only the media table. Never output the whole config file.
    config = read('/etc/robot/robotd.toml')
    if config is not None:
        table = None
        media = []
        for line in config.splitlines():
            if line.strip().startswith('['):
                table = line.strip()
            elif table == '[media]' and re.match(r'^\s*(source|width|height|fps|bitrate)\s*=', line):
                media.append(line.strip())
        report['media_overrides'] = media
    report['video_subdevices'] = {p.parent.name: read(p) for p in Path('/sys/class/video4linux').glob('v4l-subdev*/name')}
    sensors = []
    for device in Path('/sys/bus/i2c/devices').glob('*'):
        name = read(device / 'name')
        if name and re.search(r'imx|ov[0-9]|camera', name, re.I):
            driver = device / 'driver'
            sensors.append({'device': device.name, 'name': name,
                            'bound_driver': driver.resolve().name if driver.exists() else None})
    report['sensor_devices'] = sensors
    boot = read('/boot/armbianEnv.txt')
    if boot is not None:
        report['camera_boot_configuration'] = [line for line in boot.splitlines()
                                               if line.startswith(('fdtfile=', 'overlay_prefix=', 'overlays='))]
    # Filter before limiting the journal: repeated unrelated driver warnings
    # must not hide the sensor's original boot-time probe failure.
    kernel = command(['journalctl', '-k', '-b', '--no-pager',
                      '--grep=imx219|camera|rkcif|rkisp|csi|dphy', '--case-sensitive=no',
                      '-n', '120', '-o', 'short-monotonic'])
    kernel['stdout'] = '\n'.join(line for line in kernel.get('stdout', '').splitlines()
                                 if re.search(r'imx219|camera|rkcif|rkisp|csi|dphy', line, re.I))[-12000:]
    if not kernel['stdout']:
        # Some robot images do not retain kernel messages in journald. Read the
        # ring buffer too; absence from a bounded journal is not a clean probe.
        ring = command(['dmesg', '--color=never'])
        ring['stdout'] = '\n'.join(line for line in ring.get('stdout', '').splitlines()
                                   if re.search(r'imx219|camera|rkcif|rkisp|csi|dphy', line, re.I))[-12000:]
        report['camera_kernel_ring'] = ring
    report['camera_kernel_log'] = kernel
    media_log = command(['journalctl', '-u', 'mediad', '-b', '--no-pager', '-n', '120', '-o', 'short-monotonic'])
    media_log['stdout'] = '\n'.join(line for line in media_log.get('stdout', '').splitlines()
                                    if re.search(r'buffer|capture|error|failed|encoder|mpp|source', line, re.I))[-6000:]
    report['camera_media_log'] = media_log
    return report


if __name__ == '__main__':
    print(json.dumps(collect(), indent=2))
