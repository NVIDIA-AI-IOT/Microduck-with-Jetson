# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host resource readings use Linux counters, tolerate missing sensors, and cache."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from duck_app.dashboard.telemetry import HostTelemetry


def write(root, relative, value):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value)


def test_cpu_is_interval_utilization_and_shared_snapshot_is_rate_limited(tmp_path):
    now = [10.0]
    write(tmp_path, 'proc/stat', 'cpu 100 0 50 800 50 0 0 0 90 0\n')
    telemetry = HostTelemetry(tmp_path / 'proc', tmp_path / 'sys', lambda: now[0])
    assert telemetry.sample()['cpu_percent'] is None

    # 40 active ticks and 60 idle/I/O-wait ticks, ignoring duplicate guest ticks.
    write(tmp_path, 'proc/stat', 'cpu 130 0 60 850 60 0 0 0 110 0\n')
    now[0] += .5
    assert telemetry.sample()['cpu_percent'] is None
    now[0] += .5
    with ThreadPoolExecutor(max_workers=4) as pool:
        readings = list(pool.map(lambda _: telemetry.sample(), range(8)))
    assert all(reading['cpu_percent'] == 40 for reading in readings)
    readings[0]['memory']['total_mib'] = 123
    assert telemetry.sample()['memory']['total_mib'] is None

    # Counters reset or temporarily disappear: never report negative utilization.
    now[0] += 1
    write(tmp_path, 'proc/stat', 'cpu 1 0 1 1 0 0 0 0\n')
    assert telemetry.sample()['cpu_percent'] is None
    now[0] += 1
    write(tmp_path, 'proc/stat', 'cpu invalid\n')
    assert telemetry.sample()['cpu_percent'] is None


def test_jetson_sensors_and_unified_memory_use_hardware_units(tmp_path):
    write(tmp_path, 'proc/device-tree/model', 'NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super\0')
    write(tmp_path, 'proc/meminfo', 'MemTotal: 8388608 kB\nMemAvailable: 2097152 kB\nSwapTotal: 1048576 kB\nSwapFree: 524288 kB\n')
    write(tmp_path, 'sys/class/devfreq/17000000.gpu/device/load', '256\n')
    write(tmp_path, 'sys/class/thermal/thermal_zone0/type', 'cpu-thermal\n')
    write(tmp_path, 'sys/class/thermal/thermal_zone0/temp', '45000\n')
    write(tmp_path, 'sys/class/thermal/thermal_zone8/type', 'tj-thermal\n')
    write(tmp_path, 'sys/class/thermal/thermal_zone8/temp', '49343\n')
    monitor = 'sys/class/hwmon/hwmon3/'
    write(tmp_path, monitor + 'name', 'ina3221\n')
    write(tmp_path, monitor + 'in1_label', 'VDD_IN\n')
    write(tmp_path, monitor + 'in1_input', '5000\n')
    write(tmp_path, monitor + 'curr1_input', '1200\n')
    # A different power rail must not be mistaken for total module input.
    write(tmp_path, monitor + 'in2_label', 'VDD_CPU_GPU_CV\n')
    write(tmp_path, monitor + 'in2_input', '5000\n')
    write(tmp_path, monitor + 'curr2_input', '200\n')
    telemetry = HostTelemetry(tmp_path / 'proc', tmp_path / 'sys')
    result = telemetry.sample()
    assert result['device_name'] == 'Jetson Orin Nano Super'
    assert result['is_jetson'] is True
    assert result['gpu_percent'] == 25.6
    assert result['temperature_c'] == 49.3
    assert result['power_w'] == 6.0
    assert result['memory'] == {
        'total_mib': 8192, 'available_mib': 2048, 'used_mib': 6144, 'swap_used_mib': 512,
    }


def test_missing_host_sensors_are_null_and_non_jetson_is_not_mislabeled(tmp_path, monkeypatch):
    monkeypatch.setattr('duck_app.dashboard.telemetry.platform.node', lambda: 'workstation')
    result = HostTelemetry(tmp_path / 'proc', tmp_path / 'sys').sample()
    assert result['device_name'] == 'workstation'
    assert result['is_jetson'] is False
    assert all(result[key] is None for key in ('cpu_percent', 'gpu_percent', 'temperature_c', 'power_w'))
    assert all(value is None for value in result['memory'].values())


@pytest.mark.parametrize(('model', 'name'), [
    ('NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super', 'Jetson Orin Nano Super'),
    ('NVIDIA Jetson Orin Nano Developer Kit', 'Jetson Orin Nano'),
    ('NVIDIA Jetson AGX Orin Developer Kit', 'Jetson AGX Orin'),
    ('NVIDIA Jetson AGX Thor Developer Kit', 'Jetson AGX Thor'),
    ('NVIDIA Jetson Custom Carrier', 'Jetson Custom Carrier'),
])
@pytest.mark.parametrize('model_path', ['proc/device-tree/model', 'sys/firmware/devicetree/base/model'])
def test_device_tree_identity_does_not_require_a_known_jetson_family(tmp_path, model, name, model_path):
    write(tmp_path, model_path, model + '\0')
    write(tmp_path, 'proc/meminfo', 'MemTotal: 2097152 kB\nMemAvailable: 1048576 kB\n')
    result = HostTelemetry(tmp_path / 'proc', tmp_path / 'sys').sample()
    assert result['device_name'] == name
    assert result['is_jetson'] is True
    assert result['memory']['used_mib'] == 1024
    # Identity alone must not manufacture readings or imply sensor support.
    assert all(result[key] is None for key in ('gpu_percent', 'temperature_c', 'power_w'))


def test_non_jetson_board_does_not_use_tegra_sensor_interpretations(tmp_path):
    write(tmp_path, 'proc/device-tree/model', 'Example Robotics Board\0')
    write(tmp_path, 'sys/class/devfreq/17000000.gpu/device/load', '250\n')
    write(tmp_path, 'sys/class/thermal/thermal_zone0/type', 'cpu-thermal\n')
    write(tmp_path, 'sys/class/thermal/thermal_zone0/temp', '45000\n')
    result = HostTelemetry(tmp_path / 'proc', tmp_path / 'sys').sample()
    assert result['device_name'] == 'Example Robotics Board'
    assert result['is_jetson'] is False
    assert result['gpu_percent'] is None
    assert result['temperature_c'] is None


def test_invalid_readings_do_not_break_other_status_fields(tmp_path):
    write(tmp_path, 'sys/firmware/devicetree/base/model', 'NVIDIA Jetson Orin Nano Developer Kit\0')
    write(tmp_path, 'proc/meminfo', 'MemTotal: 1024 kB\nMemAvailable: malformed\nSwapTotal: 10 kB\nSwapFree: 20 kB\n')
    write(tmp_path, 'sys/class/devfreq/17000000.gpu/device/load', '1001\n')
    write(tmp_path, 'sys/class/thermal/thermal_zone0/type', 'cpu-thermal\n')
    write(tmp_path, 'sys/class/thermal/thermal_zone0/temp', '-256000\n')
    result = HostTelemetry(tmp_path / 'proc', tmp_path / 'sys').sample()
    assert result['device_name'] == 'Jetson Orin Nano'
    assert result['gpu_percent'] is None
    assert result['temperature_c'] is None
    assert result['memory'] == {
        'total_mib': 1, 'available_mib': None, 'used_mib': None, 'swap_used_mib': None,
    }
