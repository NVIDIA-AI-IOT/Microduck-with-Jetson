# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the application host's resource usage without spawning monitoring tools."""

import copy
from pathlib import Path
import platform
import re
import threading
import time


def _text(path):
    try:
        return path.read_text().strip().strip('\0')
    except (OSError, UnicodeError):
        return None


def _number(path):
    try:
        return int(_text(path))
    except (TypeError, ValueError):
        return None


class HostTelemetry:
    """One shared, at-most-once-per-second snapshot for all dashboard viewers.

    CPU utilization uses counter differences between snapshots, so the first
    observation has no utilization value. Missing or unreadable sensors remain
    null; they must not prevent robot status from reaching the dashboard.
    """

    def __init__(self, proc=Path('/proc'), sys=Path('/sys'), clock=time.monotonic):
        self.proc, self.sys, self.clock = Path(proc), Path(sys), clock
        self.lock = threading.Lock()
        self.previous_cpu = None
        self.cached = None
        self.last_sample = None
        model = (_text(self.proc / 'device-tree/model')
                 or _text(self.sys / 'firmware/devicetree/base/model') or '')
        self.is_jetson = 'jetson' in model.lower()
        name = re.sub(r'^NVIDIA\s+', '', model, flags=re.IGNORECASE)
        if self.is_jetson:
            # Keep the board's own product name, without a model-family table.
            # These carrier descriptions add length without identifying the SoC.
            name = re.sub(r'\b(?:Engineering Reference|Developer Kit)\b', '', name, flags=re.IGNORECASE)
        self.device_name = ' '.join(name.split()) or platform.node() or 'Application host'
        self.gpu_load = None
        self.temperature = None
        self.power_inputs = None
        if self.is_jetson:
            self._find_sensors()

    def _find_sensors(self):
        for device in sorted((self.sys / 'class/devfreq').glob('*.gpu')):
            self.gpu_load = device / 'device/load'
            break
        zones = {}
        for zone in (self.sys / 'class/thermal').glob('thermal_zone*'):
            zones[_text(zone / 'type')] = zone / 'temp'
        # tj-thermal is the chip junction reading; CPU is a useful fallback.
        self.temperature = zones.get('tj-thermal') or zones.get('cpu-thermal')
        for monitor in sorted((self.sys / 'class/hwmon').glob('hwmon*')):
            if _text(monitor / 'name') != 'ina3221':
                continue
            for label in monitor.glob('in*_label'):
                if _text(label) == 'VDD_IN':
                    channel = label.name.removeprefix('in').removesuffix('_label')
                    self.power_inputs = (monitor / f'in{channel}_input', monitor / f'curr{channel}_input')
                    return

    def _cpu(self):
        try:
            with (self.proc / 'stat').open() as stream:
                fields = stream.readline().split()
            if fields[0] != 'cpu' or len(fields) < 5:
                raise ValueError('Missing aggregate CPU counters')
            # guest/guest_nice are already included in user/nice. Count each
            # tick once; idle plus I/O wait are not active CPU execution.
            ticks = [int(value) for value in fields[1:9]]
            if any(value < 0 for value in ticks):
                raise ValueError('Invalid CPU counters')
            current = (sum(ticks), ticks[3] + (ticks[4] if len(ticks) > 4 else 0))
        except (OSError, ValueError, IndexError):
            self.previous_cpu = None
            return None
        previous, self.previous_cpu = self.previous_cpu, current
        if previous is None:
            return None
        total, idle = current[0] - previous[0], current[1] - previous[1]
        if total <= 0 or not 0 <= idle <= total:
            return None
        return round(100 * (total - idle) / total, 1)

    def _memory(self):
        values = {}
        for line in (_text(self.proc / 'meminfo') or '').splitlines():
            key, _, rest = line.partition(':')
            if key not in {'MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree'}:
                continue
            try:
                value = int(rest.split()[0])
                if value >= 0:
                    values[key] = value / 1024
            except (ValueError, IndexError):
                pass
        total, available = values.get('MemTotal'), values.get('MemAvailable')
        used = total - available if total is not None and available is not None and total >= available else None
        swap_total, swap_free = values.get('SwapTotal'), values.get('SwapFree')
        swap_used = swap_total - swap_free if swap_total is not None and swap_free is not None and swap_total >= swap_free else None
        return {key: round(value, 1) if value is not None else None for key, value in (
            ('total_mib', total), ('available_mib', available), ('used_mib', used), ('swap_used_mib', swap_used))}

    def sample(self):
        with self.lock:
            now = self.clock()
            if self.cached is not None and now - self.last_sample < 1:
                return copy.deepcopy(self.cached)
            gpu = _number(self.gpu_load) if self.gpu_load is not None else None
            temperature = _number(self.temperature) if self.temperature is not None else None
            power = None
            if self.power_inputs:
                voltage, current = map(_number, self.power_inputs)
                if voltage is not None and current is not None and voltage >= 0 and current >= 0:
                    # hwmon exposes voltage in mV and current in mA.
                    power = round(voltage * current / 1_000_000, 2)
            self.cached = {
                'device_name': self.device_name,
                'is_jetson': self.is_jetson,
                'cpu_percent': self._cpu(),
                # Tegra's GPU load is expressed in tenths of a percent.
                'gpu_percent': round(gpu / 10, 1) if gpu is not None and 0 <= gpu <= 1000 else None,
                'memory': self._memory(),
                'temperature_c': round(temperature / 1000, 1) if temperature is not None and -40000 <= temperature <= 150000 else None,
                'power_w': power,
            }
            self.last_sample = now
            return copy.deepcopy(self.cached)
