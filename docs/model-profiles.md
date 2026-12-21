<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Add a model or a machine profile

The app uses a **model profile** to select the server for each role, and the launcher starts or reuses those servers. To change models or move
to another machine, edit or add one JSON file in [`config/models/`](../config/models/).

For a separately served VLM, start with [VLM setup](vlm-setup.md): it saves a
local profile while retaining the planner. HIL and physical launchers select
`DUCK_MODEL_PROFILE`, then Jetson's `data/model-profile`; `jetson-backend`
(with vision disabled) is used when neither is set. Backend installation is described in
[Jetson setup](jetson-setup.md); it does not install a VLM runtime.

## Roles

| Role | Used for | API kinds |
|---|---|---|
| `llm` | Hermes tool selection and replies | `openai-chat` |
| `vlm` | Live camera questions (`inspect_scene`) | `openai-chat-vision`, `native-trt` |

The `vlm` role enables the camera inspection tool.
Network roles must use a numeric loopback URL ending in `/v1`; set `"allow_remote": true`
on a role to accept another host.

## Shipped profiles

| Profile | Machine | Models |
|---|---|---|
| `jetson-backend` (Jetson launcher default) | Jetson Orin Nano | Nemotron E2B planner; VLM configured separately |
| `jetson-hil` (optional Cosmos recipe) | Jetson Orin Nano | Nemotron E2B through llama.cpp/Vulkan; Cosmos3-Edge INT4 AWQ through TensorRT Edge-LLM 0.12.1 HTTP |
| `qwen-0.8b-q8` (generic launcher default) | Jetson Orin Nano | Legacy stack: Qwen3.5-0.8B Q8 in llama.cpp and the Cosmos3-Edge INT4 TensorRT engine |
| `qwen-2b-q4` | Jetson Orin Nano | Legacy stack: Qwen3.5-2B Q4 in llama.cpp and the Cosmos3-Edge INT4 TensorRT engine |
| `rtx-pro` | RTX PRO workstation | Nemotron-3.5-Bolt-E4B Q4_K_M (llama.cpp Docker), Cosmos3-Edge (vLLM Docker) |
| `rtx-spark` | Windows Arm RTX Spark | The same models through existing loopback servers. Bolt runs on Windows, and Cosmos runs in WSL2. |

Orin Nano shares its 8 GB between CPU and GPU; measure the complete model stack
on the target before using another profile.

The launcher picks `--model-profile`, then `DUCK_MODEL_PROFILE`, then the name in
`data/model-profile`, then the default. `0.8b-q8` and `2b-q4` remain accepted.
A relative `model_dir` is inside the checkout. `DUCK_MODEL_DIR` overrides `model_dir`, and `DUCK_LLM_URL` / `DUCK_LLM_MODEL` override the
LLM endpoint.

For the optional Qwen profiles, place `Qwen3.5-0.8B-Q8_0.gguf` or
`Qwen3.5-2B-Q4_0.gguf` in `data/jetson-runtime/models`, or set `DUCK_MODEL_DIR`
to the folder containing that file. Install a compatible `llama-server` on your
`PATH`, or set `DUCK_LLAMA_SERVER` to its executable path. The launcher checks
for the model before starting; it does not download Qwen weights.

The legacy `native-trt` profiles require a separately prepared Cosmos runtime
under `data/cosmos3-edge-basic`; set the VLM role's `cosmos_root` to your own
installation if needed. That field accepts `{root}` and `{model_dir}`. This
legacy engine layout is separate from the HTTP runtime prepared by the optional
[Cosmos3-Edge guide](cosmos3-edge.md).

## Add a model

1. Serve it with an OpenAI-compatible API, or describe how to start it under `services`.
2. Point the role at it: `api`, `base_url`, and `model` (the id the server reports in
   `/v1/models`, e.g. llama.cpp's `--alias`).
3. Add role settings as needed:
   - `llm`: `context`, `min_context`, `context_check` (`llamacpp-props`, `openai-models`
     or `none`), `thinking`, `sampling`.
   - `vlm`: `context`, `max_tokens`, `max_image_side`, `timeout_s`, `thinking`, `sampling`,
     `api_key_env` (the name of an environment variable, never its secret value).
4. Run the checks below. Tool selection is model-specific, so always rerun the Hermes evaluation.

## Services

A role's `service` names an entry the launcher may start.

- `"kind": "process"` runs `command` with optional `env`.
- `"kind": "docker"` runs `docker run --rm --name <container>` with `gpus`, `publish`,
  `volumes`, `docker_options`, `image`, then `args`.

Strings may use `{model_dir}`, `{root}`, `{model}` (the role's model id) and `{context}`
(the role's `context`). Double any literal braces, e.g. `'{{"image": 1}}'`.
`requires` lists files that must exist before starting, `startup_timeout_s` bounds the
wait for `/health`, and `min_available_mib` refuses to start under memory pressure.

For HTTP VLMs, readiness checks `/v1/models`; `/health` is not required.
Optional Bearer authentication is applied to discovery and image requests.
The launcher reuses a ready server reporting the expected model and leaves it
running on exit. It stops only what it started. It refuses to start a Docker service
whose container name already exists, rather than adopting or removing it.
`scripts/launch.py --models-only` starts the servers without the dashboard.
The `jetson-hil` profile defaults to a 65,536-token Nemotron context. Before
starting the dashboard, the launcher checks the context reported by the LLM
against the planner's requirement.

The optional `jetson-hil` Cosmos service uses the model ID `cosmos3-edge-int4` at
`http://127.0.0.1:18200/v1`. Its runtime and engine cache are prepared separately using
[the Cosmos guide](cosmos3-edge.md); the launch command verifies that cache before
starting the official `trtedge serve` process. It uses a 2,048-token input limit,
2,304-token KV capacity, up to 512 image tokens, and at most 200 generated tokens.
The image client resizes each frame to fit within 704 pixels and allows 180
seconds per request. `thinking` is disabled.

TensorRT Edge-LLM accepts the OpenAI image-chat request and JSON-schema response
format used by the app. Its sampling field is `repetition_penalty`, rather than
llama.cpp's `repeat_penalty`; unsupported fields are rejected. Keep model-server
settings specific to their service. See [Cosmos3-Edge](cosmos3-edge.md) for the
pinned runtime, checkpoint, and build procedure.

## Add a machine

Copy the closest profile, then change `model_dir`, the GPU selection (`gpus` or
`CUDA_VISIBLE_DEVICES`), the ports and the memory limits. The
[model checksum manifest](../config/model-assets.json) covers `rtx-pro` and
`rtx-spark`. Verify files after copying one of those
profiles' weights by replacing `PROFILE_NAME` below with its name.

```bash
python3 scripts/models/model_assets.py --verify --model-profile PROFILE_NAME
```

Use `--only <directory>` to verify specific directories listed in the manifest.

For the optional `jetson-hil` Cosmos recipe, use the preparation flow in [Cosmos3-Edge](cosmos3-edge.md).
It downloads the pinned source model and builds engines on the target Jetson.

## Compact planner

Set `DUCK_PLANNER_PROFILE=compact` for a physical robot using `stock_direct`.
Use a model server with a 4,096-token context, such as
the `0.8b-q8` profile with `DUCK_QWEN_CONTEXT=4096`. The launcher checks the
context and turns thinking off for compact tool selection.

## Checks

Replace `PROFILE_NAME` with the profile being evaluated.

```bash
DUCK_MODEL_PROFILE=PROFILE_NAME python3 scripts/evaluation/eval_live_agent.py --repeats 3 --output data/validation/hermes-eval.json
```

This evaluates tool selection through Hermes with stand-in robot tools.
