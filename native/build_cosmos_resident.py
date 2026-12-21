#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile one project-owned resident executable against the installed SDK build."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

p = argparse.ArgumentParser()
p.add_argument('--sdk', type=Path, default=Path('/home/jetson/cosmos3-edge-basic/TensorRT-Edge-LLM'))
a = p.parse_args()
root = Path(__file__).resolve().parent
sdk = a.sdk.resolve()
out = root / 'build'
out.mkdir(exist_ok=True)
source = root / 'cosmos_resident.cpp'
compiler = '/usr/bin/aarch64-linux-gnu-g++'
cuda = Path('/usr/local/cuda/targets/sbsa-linux')
includes = [sdk/'cpp', sdk/'examples/utils', sdk/'3rdParty/nlohmannJson/include',
            sdk/'3rdParty/stb', sdk/'3rdParty/miniaudio', cuda/'include']
obj = out/'cosmos_resident.o'
binary = out/'duck_cosmos_resident'
compile_cmd = [compiler, '-std=gnu++17', '-O2', '-DNDEBUG', '-Wall', '-Wextra', '-Wno-deprecated-declarations',
               '-DTRT_EDGELLM_CUDA_LIBRARY_T_COMPAT', *[f'-I{path}' for path in includes], '-c', str(source), '-o', str(obj)]
libs = [sdk/'build/cpp/libedgellmCore.a', sdk/'build/examples/utils/libexampleUtils.a',
        sdk/'build/cpp/libedgellmCore.a', sdk/'cpp/kernels/cuteDSLArtifact/aarch64/sm_87/libcutedsl_aarch64.a']
device_link = sdk/'build/examples/llm/CMakeFiles/llm_inference.dir/cmake_device_link.o'
link_cmd = [compiler, str(obj), str(device_link), '-o', str(binary), f'-L{cuda}/lib', f'-L{cuda}/lib/stubs',
            '-Wl,--unresolved-symbols=ignore-in-shared-libs', f'-Wl,-rpath,{cuda}/lib', *map(str, libs),
            '-lcuda', '-lnvonnxparser', '-lnvinfer', '-lcudart', '-ldl', '-lcudadevrt', '-lcudart_static', '-lrt', '-lpthread']
subprocess.run(compile_cmd, check=True)
subprocess.run(link_cmd, check=True)
manifest = {'sdk': str(sdk), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
            'compile': compile_cmd, 'link': link_cmd}
(out/'build-manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
print(json.dumps({'binary':str(binary), 'sha256':manifest['binary_sha256']}))
