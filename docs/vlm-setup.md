<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Connect a vision-language model

Microduck sends camera questions to a configurable vision API. Choose and serve
your model independently, then provide its URL and model ID. Neither the
application nor the Jetson installer requires Cosmos or TensorRT Edge-LLM.
The planner and VLM may use different servers and runtimes.

## Choose and start a server

The vision server must support:

- `GET /v1/models`, including the exact served model ID.
- `POST /v1/chat/completions` with text and an `image_url` containing a JPEG
  data URL, `model` and `max_tokens`.
- A non-streaming response containing `choices[0].message.content` as text.

A separate `/health` route is not required. The app sends one image per request.
Optional object-location operations also require JSON-schema `response_format`
and a model able to return normalized bounding boxes. A basic camera-answer
check does not establish grounding accuracy or suitability for navigation.

Follow your model/runtime's installation and serving instructions. For Cosmos,
use [Cosmos3-Edge with TensorRT Edge-LLM](cosmos3-edge.md), including its optional
Nano memory helper. A prepared compatible checkpoint avoids doing quantization
again. Other models do not need any Cosmos preparation files.

Start the vision server before launching Microduck. On an 8 GB device, measure
its RAM use alongside the planner, controller and dashboard. Endpoint
compatibility does not imply that every model fits on that device.

## Configure on Jetson

From the Jetson checkout, replace the example URL and model ID:

```sh
curl --fail http://127.0.0.1:18200/v1/models
python3 scripts/configure_vlm.py \
  --base-url http://127.0.0.1:18200/v1 --model YOUR_VLM_MODEL_ID
```

This saves `data/vlm-profile.json` and selects it in `data/model-profile`.
Both are local, Git-ignored configuration. It keeps the bundled Nemotron planner
settings and configures the VLM as an independently managed service. It does
not download models, start servers, or require a Cosmos checkpoint/manifest.
Use `--base-profile NAME_OR_PATH` to preserve a different planner configuration.

The API URL is resolved **from Jetson**, not from the browser or workstation.
Loopback means the VLM runs on Jetson. To use another host, explicitly opt in:

```sh
python3 scripts/configure_vlm.py --replace \
  --base-url http://VISION_HOST:8000/v1 --model YOUR_VLM_MODEL_ID --allow-remote
```

`--replace` updates an existing local VLM profile. It replaces its VLM-specific
settings with generic defaults and preserves its planner. An explicit
`--base-profile` selects a different planner configuration. Custom sampling parameters, image size and timeouts can be edited in
the resulting JSON. Model-specific fields such as `thinking` are omitted unless
you add them for a server that supports them.

For a server requiring authentication, add `--api-key-env MICRODUCK_VLM_API_KEY`.
Set that variable in the environment running the dashboard and connection check;
only the variable's name is saved in JSON. A remote non-interactive SSH launch
does not inherit exports from a separate interactive terminal. Arrange the
variable in that Jetson launch environment, or use a local server without API
authentication. Never put credentials in the URL or commit them in a profile.

## Verify and launch

After [Jetson backend setup](jetson-setup.md), check the selected endpoint:

```sh
data/jetson-runtime/venv/bin/python scripts/configure_vlm.py --check
```

Use your `HIL_HOME/venv/bin/python` if the runtime lives elsewhere. This sends a
small synthetic image and checks the served model ID and image-chat response.
It makes no configuration changes and does not start or stop services.

Then follow [Connect and run HIL](../deploy/hil/README.md), or
[Physical Microduck setup](supervised-control.md). Both launchers read the
selection **on Jetson**. `DUCK_MODEL_PROFILE` overrides `data/model-profile`;
unset it if you want the saved selection. With neither setting,
`jetson-backend` starts the planner and robot controls with vision disabled.
For an existing launcher-managed Cosmos installation, explicitly select
`jetson-hil` as described in the [Cosmos guide](cosmos3-edge.md#optional-let-microduck-start-the-cosmos-server).

The launcher leaves independently managed VLM servers running on exit. An
unavailable external VLM is reported and camera questions fail clearly; robot
controls can still be used. For launcher-managed servers, use the optional
`services` configuration in [model profiles](model-profiles.md).

Ask **“What do you see?”** and compare the answer with Robot POV. Hermes always
uses the connected robot's POV; selecting an outside Isaac camera changes only
the dashboard display. Test real camera questions after the synthetic API check.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Connection refused | Server is running and its host/port are reachable from Jetson |
| Model ID mismatch | Use the exact ID advertised by `/v1/models` |
| HTTP 401/403 | The configured key variable is present in the actual dashboard/check process |
| HTTP 400 on an image question | Server supports JPEG data URLs and the request fields configured in the profile |
| HTTP 400 only for object location | Server supports JSON-schema output and the model supports grounding |
| Previous Cosmos settings still appear | Inspect `DUCK_MODEL_PROFILE` and Jetson's `data/model-profile`; restart the dashboard after changing profiles |
| Out of memory | Use a smaller model or reduce its serving context/image settings; prepare/build with other models stopped |
