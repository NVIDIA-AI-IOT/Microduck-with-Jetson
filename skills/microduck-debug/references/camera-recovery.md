# Camera failure decision tree

The normal path is sensor → Rockchip capture/ISP → encoder → WebRTC → PC browser
decode. The browser sends one requested, resized JPEG to Jetson for Cosmos.
The app does not continuously decode video on Jetson.

## Colour bars, with working telemetry

- Inspect `robotctl configure --list --json` and the effective media setting.
  `media.source=test` explicitly selects synthetic video. It is not an H.264
  decode artifact. The stock `media.video` response does not expose source
  selection; do not invent a `source` field or infer one from missing intrinsics.
- Check the sensor's kernel driver binding and current-boot initialization
  messages. `/dev/video*` entries can exist without a functioning image sensor.
- If the sensor is bound and producing images, restore `media.source=camera`
  through the installed firmware's supported configuration mechanism (check
  its help), preserving the previous setting. Reconnect the stream and inspect
  the picture. If capture fails, report it; do not call a rollback to test video
  a successful camera recovery.
- If sensor probing fails, changing source or restarting `mediad` cannot repair
  sensor communication. Preserve access, collect the diagnostic bundle, and
  use manufacturer guidance before hardware work. Error `-5` is an I/O failure,
  not a diagnosis of which component, contact, power rail or setting caused it.

## Empty/stalled video with a bound, working sensor

- Check for capture-buffer errors and retained WebRTC consumers. Close only
  known extra test peers; finish the browser's `endSession` and peer close.
- If logs support a stalled media process, a scoped `mediad` restart can recover
  it. Do not restart `robotd` or `padd` as a camera troubleshooting shortcut.
- ICE `connected` is not a received frame. The app's first-frame timeout must
  remain armed until an actual frame callback. Check both the incoming frames
  and the dashboard heartbeat when diagnosing a stall.
- For high CPU/low fps, inspect the effective encoder and conversion pipeline
  before claiming software fallback. The historical `videoflip` issue is a
  different layer from sensor-probe failure. Avoid CPU rotation on the duck;
  the browser already applies `media.video.rotate`.

## Known incidents from this chat

**2026-11-03, lavender-star:** the sensor worked, but retained automated browser
connections exhausted capture buffers. Closing those test peers and restarting
only `mediad` restored 720 × 1280 displayed video at about 15 fps. The first-frame
timeout was also fixed so ICE success alone no longer suppresses recovery.
That fix was already present when the November 12 failure was investigated.

**2026-11-12, cream-backoco, firmware 0.17.9:** effective media source was `test`.
The IMX219 device at `2-0010` had no bound driver. Current-boot kernel messages:

```text
Reading register 100 from 10 failed
Error -5 setting default controls
probe of 2-0010 failed with error -5
```

The selected board/overlay declared the IMX219 camera, but declaration did not
prove sensor communication. A preceding rebind attempt repeated the failure.
No subsequent recovery was demonstrated. Working telemetry and colour bars
proved transport availability only. This is not the earlier buffer failure.

The browser now recognizes the known SMPTE pattern, labels it as test video and
blocks still-image inspection. This diagnostic cannot certify arbitrary other
frames as physical camera images and does not repair the underlying sensor.

## Primary references

- [Upstream media API implementation](https://github.com/pollen-robotics/microduck/blob/main/mediad/src/session.rs)
- [Upstream protocol](https://github.com/pollen-robotics/microduck/blob/main/duck-ipc-proto/src/lib.rs)
- [Hardware video path fix, PR 160](https://github.com/pollen-robotics/microduck/pull/160)
- [Thermal diagnostics, PR 307](https://github.com/pollen-robotics/microduck/pull/307)

These links may change; compare the installed firmware's revision before using
current upstream commands or assuming a fix is installed.
