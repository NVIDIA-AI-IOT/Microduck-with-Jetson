# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise installation ordering and read-only checks without host mutations."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/setup_workstation.sh"
ORT_VERSION_FILE = ROOT / "sim/pollen/onnxruntime-version"
IMAGE = next(ast.literal_eval(node.value) for node in ast.parse((ROOT / "sim/launch.py").read_text()).body
             if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ISAAC_IMAGE"
                                                    for t in node.targets))


@pytest.fixture
def setup_host(tmp_path):
    checkout = tmp_path / "checkout with spaces"
    (checkout / "scripts").mkdir(parents=True)
    shutil.copyfile(SCRIPT, checkout / "scripts/setup_workstation.sh")
    (checkout / "sim").mkdir()
    (checkout / "sim/launch.py").write_text(f"ISAAC_IMAGE = {IMAGE!r}\n")
    sim = checkout / "sim"
    data = sim / "data"
    data.mkdir(parents=True)
    (sim / "pollen").mkdir()
    shutil.copyfile(ORT_VERSION_FILE, sim / "pollen/onnxruntime-version")
    payload_dir = tmp_path / "payloads"
    payloads = {"runtime/policies/current/walk.onnx": b"policy", "microduck_allcollisions_backlash.usd": b"robot"}
    entries = []
    for name, contents in payloads.items():
        source = payload_dir / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(contents)
        entries.append({"path": name, "url": source.as_uri(), "sha256": hashlib.sha256(contents).hexdigest()})
    (data / "assets.json").write_text(json.dumps({"files": entries}))
    (data / "cafe_layout.usda").write_text("layout")
    for name in ("Start.png", "CafeSign.png"):
        (data / name).write_bytes(name.encode())
    # Use the real fetcher with local payloads; only scene composition, which needs USD, is replaced.
    fetcher = (ROOT / "sim/fetch_assets.py").read_text()
    (sim / "fetch_assets.py").write_text(fetcher.replace("if __name__ == '__main__':", (
        "def prepare_scene(root):\n    (root / 'cafe_scene_flat.usdc').write_bytes(b'scene')\n\n\n"
        "if __name__ == '__main__':"), 1))
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    dispatcher = binary_dir / "dispatch"
    dispatcher.write_text(f"#!{sys.executable}\n" + r'''
import json, os, sys
from pathlib import Path
name = Path(sys.argv[0]).name
args = sys.argv[1:]
with open(os.environ["COMMAND_LOG"], "a") as stream:
    stream.write(json.dumps([name, args]) + "\n")
if name == "uname":
    print(os.environ.get("MOCK_ARCH", "x86_64"))
elif name == "sed" and args[-1] == "/etc/os-release":
    print(os.environ.get("MOCK_OS_VERSION", "24.04") if "VERSION_ID" in " ".join(args) else "ubuntu")
elif name == "docker":
    image = Path(os.environ["MOCK_IMAGE"])
    if args[:2] == ["image", "inspect"]:
        raise SystemExit(0 if image.exists() else 1)
    if args[0] == "pull":
        image.touch()
    if args[0] == "run" and os.environ.get("MOCK_GPU_FAIL"):
        raise SystemExit(37)
elif name in ("python3.12", "python"):
    if args[:2] == ["-m", "venv"]:
        python = Path(args[2]) / "bin/python"
        python.parent.mkdir(parents=True, exist_ok=True)
        python.symlink_to(os.environ["MOCK_DISPATCHER"])
    elif args[:2] == ["-m", "pip"] or args[0] == "-c":
        pass
    else:
        os.execv(sys.executable, [sys.executable, *args])
elif name == "dpkg-query":
    if os.environ.get("MOCK_MISSING_PACKAGES"):
        raise SystemExit(1)
    print("install ok installed", end="")
elif name == "sudo":
    os.execvp(args[0], args)
''')
    dispatcher.chmod(0o755)
    for command in ("uname", "sed", "nvidia-smi", "docker", "python3.12", "dpkg-query", "sudo", "apt-get",
                    "git", "rsync", "ssh"):
        (binary_dir / command).symlink_to(dispatcher)
    home = tmp_path / "home"
    home.mkdir()
    env = {"PATH": f"{binary_dir}:{os.defpath}", "HOME": str(home),
           "XDG_CACHE_HOME": str(tmp_path / "cache"), "COMMAND_LOG": str(tmp_path / "commands.jsonl"),
           "MOCK_IMAGE": str(tmp_path / "image"), "MOCK_DISPATCHER": str(dispatcher)}
    return checkout, env


def run_setup(host, *args, **extra_env):
    checkout, env = host
    return subprocess.run(["bash", str(checkout / "scripts/setup_workstation.sh"), *args],
                          cwd=checkout.parent, env={**env, **extra_env}, text=True, capture_output=True)


def commands(host):
    log = Path(host[1]["COMMAND_LOG"])
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def test_setup_from_another_directory_prepares_clone_and_can_be_repeated(setup_host):
    result = run_setup(setup_host, MOCK_MISSING_PACKAGES="1")
    assert result.returncode == 0, result.stderr
    checkout, env = setup_host
    assert (checkout / ".venv/bin/python").is_file()
    recorded = commands(setup_host)
    assert any(name == "apt-get" and args[0] == "install" and "python3.12-venv" in args for name, args in recorded)
    assert not any(name == "apt-get" and "git-lfs" in args or name == "git" and args[:1] == ["lfs"]
                   for name, args in recorded)
    assert any(name == "python" and args[:3] == ["-m", "pip", "install"] and f"onnxruntime=={ORT_VERSION_FILE.read_text().strip()}" in args
               for name, args in recorded)
    assert ["docker", ["pull", IMAGE]] in recorded
    assert ["docker", ["run", "--rm", "--gpus", "device=0", "--entrypoint", "nvidia-smi", IMAGE]] in recorded
    assert any(name == "python" and args[0].endswith("fetch_assets.py") for name, args in recorded)
    Path(env["COMMAND_LOG"]).unlink()
    again = run_setup(setup_host)
    assert again.returncode == 0, again.stderr
    assert not any(name == "docker" and args[0] == "pull" for name, args in commands(setup_host))
    assert not any(name == "python3.12" and args[:2] == ["-m", "venv"] for name, args in commands(setup_host))


def test_check_does_not_install_download_start_container_or_write_cache(setup_host):
    assert run_setup(setup_host).returncode == 0
    checkout, env = setup_host
    cache = Path(env["XDG_CACHE_HOME"])
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in cache.rglob("*") if p.is_file()}
    Path(env["COMMAND_LOG"]).unlink()
    result = run_setup(setup_host, "--check")
    assert result.returncode == 0, result.stderr
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in cache.rglob("*") if p.is_file()}
    for name, args in commands(setup_host):
        assert name not in ("sudo", "apt-get", "dpkg-query")
        assert not (name == "docker" and args[0] in ("pull", "run"))
        assert not (name == "python" and args[:2] == ["-m", "pip"])
        # Check mode may only verify the cache; the fetcher's default run downloads.
        assert not (name == "python" and args[0].endswith("fetch_assets.py") and args[1:] != ["--verify"])


def test_check_detects_corrupt_assets_without_repairing_them(setup_host):
    assert run_setup(setup_host).returncode == 0
    policy = next(Path(setup_host[1]["XDG_CACHE_HOME"]).rglob("walk.onnx"))
    policy.write_bytes(b"corrupt")
    result = run_setup(setup_host, "--check")
    assert result.returncode != 0
    assert "checksum mismatch" in result.stderr
    assert policy.read_bytes() == b"corrupt"


def test_check_accepts_cache_prepared_by_the_real_asset_fetcher(setup_host, monkeypatch):
    checkout, env = setup_host
    fetcher_path = checkout / "sim/fetch_assets.py"
    shutil.copyfile(ROOT / fetcher_path.relative_to(checkout), fetcher_path)
    spec = importlib.util.spec_from_file_location("workstation_asset_fetcher", fetcher_path)
    fetcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetcher)
    payloads = {"runtime/policies/current/walk.onnx": b"policy", "microduck_allcollisions_backlash.usd": b"robot"}

    def download(item, cache):
        path = cache / item["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payloads[item["path"]])

    monkeypatch.setattr(fetcher, "download", download)
    monkeypatch.setattr(fetcher, "prepare_scene", lambda cache: (cache / "cafe_scene_flat.usdc").write_bytes(b"scene"))
    monkeypatch.setenv("XDG_CACHE_HOME", env["XDG_CACHE_HOME"])
    cache = fetcher.ensure_assets()
    python = checkout / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(env["MOCK_DISPATCHER"])
    Path(env["MOCK_IMAGE"]).touch()

    result = run_setup(setup_host, "--check")
    assert result.returncode == 0, result.stderr
    assert str(cache) in result.stdout
    assert not any(name == "python" and args[0].endswith("fetch_assets.py") and args[1:] != ["--verify"]
                   for name, args in commands(setup_host))


def test_failed_gpu_container_check_stops_before_asset_fetch(setup_host):
    result = run_setup(setup_host, MOCK_GPU_FAIL="1")
    assert result.returncode != 0
    assert "NVIDIA Container Toolkit" in result.stderr
    assert not any(name == "python" and args[0].endswith("fetch_assets.py") for name, args in commands(setup_host))
    assert not Path(setup_host[1]["XDG_CACHE_HOME"]).exists()


def test_check_missing_image_does_not_pull_it(setup_host):
    assert run_setup(setup_host).returncode == 0
    env = setup_host[1]
    Path(env["MOCK_IMAGE"]).unlink()
    Path(env["COMMAND_LOG"]).unlink()
    result = run_setup(setup_host, "--check")
    assert result.returncode != 0
    assert "run setup without --check" in result.stderr
    assert not any(name == "docker" and args[0] == "pull" for name, args in commands(setup_host))


def test_unsupported_platform_stops_before_installing(setup_host):
    result = run_setup(setup_host, MOCK_OS_VERSION="22.04")
    assert result.returncode != 0
    assert "Ubuntu 24.04" in result.stderr
    assert not any(name in ("apt-get", "sudo", "docker") for name, _ in commands(setup_host))


def test_help_does_not_probe_or_modify_the_host(setup_host):
    result = run_setup(setup_host, "--help")
    assert result.returncode == 0
    assert "--check" in result.stdout
    assert commands(setup_host) == []
