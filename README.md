# OAK-D Lite tools: live viewer, recorder, playback

Python tools for the Luxonis **OAK-D Lite** (1x IMX214 RGB camera, 2x OV7251 640x480
global-shutter mono cameras, optional BMI270 IMU). They use the **DepthAI v3 API**
(tested with depthai 3.13.0, Python 3.9, Windows 11, OAK-D-LITE-AF on USB 3).

| File | Purpose |
| --- | --- |
| `oak_live_viewer.py` | Live view of every stream, with parameters on screen, a 3D point cloud and an info panel |
| `oak_recorder.py` | Records all streams and parameters to a timestamped folder |
| `oak_playback.py` | Replays a recording (video, depth, point clouds, metadata) |
| `oak_accuracy_test.py` | Depth accuracy tests E1-E3 (distance, width, flatness) with PASS/FAIL |
| `oak_device_info.py` | Prints and saves every parameter the camera reports at start-up |
| `oak_info_panel.py` | Info-window pages shared by the viewer and the recorder |
| `oak_utils.py` | Helpers shared by all three scripts (device info, calibration, metadata, FPS, depth/point-cloud code) |

Each script has a `CONFIG` section at the top (FPS, resolutions, stereo settings, depth range and so on).

---

## Installation

```powershell
python -m pip install --upgrade depthai opencv-python numpy open3d av
```

`av` (PyAV) is optional. The recorder uses it to wrap the recorded H.264/H.265 streams into
`.mp4` without re-encoding. Without it, you get the raw `.h264`/`.h265` files, which VLC
also plays.

Connect the camera **directly to a USB 3 port** with a data cable. Quick check:

```powershell
python -c "import depthai as dai; print(dai.__version__, dai.Device.getAllAvailableDevices())"
```

If no device is found, the scripts stop with a message listing what to check.

---

## 1. Live viewer: `oak_live_viewer.py`

```powershell
python oak_live_viewer.py
```

**Windows**

| Window | Content |
| --- | --- |
| Color (RGB) | 1280x720 RGB preview |
| Left mono / Right mono | 640x480 OV7251 images |
| Depth | Depth aligned to RGB (640x360, shown at 2x), colorized, with a distance color bar. **Click a pixel** to get its distance in mm and X, Y, Z (mm, camera frame). The value updates live, and the click is also printed in the console |
| Disparity | Raw disparity, colorized |
| OAK-D Lite point cloud | Open3D window with the live point cloud, colored from the aligned RGB image. Use the mouse to rotate and zoom |
| Info | 4 pages, refreshed every 1 s; press `p` to switch. **Overview**: device, firmware, board (EEPROM) data, factory/user calibration, chip temperatures, CPU, DDR/CMX/heap memory, IMU rate, accel (with \|a\| vs gravity) and gyro. **Streams**: per stream (color, aligned color, left, right, depth, disparity): resolution, format, measured FPS, sequence number, exposure, ISO, lens position, white balance, sensor mode, source size, field of view, frame intrinsics, depth fill, RGB control state, effective stereo settings. **Cameras & sensor modes**: every sensor mode of each camera (resolution, FPS range, sensor area), stereo pairs. **Calibration**: intrinsics, distortion, FOV, extrinsics, baseline |

Each image window shows its stream's resolution, **measured FPS** (from device timestamps),
sequence number, device timestamp, exposure time, ISO, lens position, color temperature,
and (camera windows) the sensor mode, source size and field of view.
"n/a" means the stream doesn't report that value. The fixed-focus mono cameras have no lens
position, for example.

The calibration is also printed to the console at startup, followed by a one-line status
every second.

**Keyboard** (click an OpenCV window first so it has focus; the list is also printed at startup)

| Key | Action |
| --- | --- |
| `q` / `Esc` | Quit |
| `s` | Snapshot to `snapshots/`: color PNG, aligned color PNG, **16-bit depth PNG (mm)**, point cloud `.ply`, and a JSON with intrinsics and metadata |
| `e` | Toggle RGB auto-exposure. When switched off, manual exposure starts from the current auto values |
| `i` / `k` | RGB exposure time up / down (x1.25 per step, switches to manual) |
| `o` / `l` | RGB ISO up / down (x1.25 per step, switches to manual) |
| `f` | Toggle RGB autofocus (continuous). When switched off, focus is held at the current lens position |
| `.` / `,` | Manual focus: lens position +5 / -5 (0..255) |
| `c` | Clear the measured depth point |
| `p` | Next Info page (Overview / Streams / Cameras & sensor modes / Calibration) |

---

## 2. Recorder: `oak_recorder.py`

```powershell
python oak_recorder.py                                  # 1080p @ 30 FPS until Ctrl+C
python oak_recorder.py --duration 60                    # 60 seconds
python oak_recorder.py --color-res 720p --fps 30 --pcl-every 60 --no-preview
python oak_recorder.py --color-res 4k                   # 4K (runs at 15 FPS, see limits below)
python oak_recorder.py --codec h265 --output D:\data\run1
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--duration S` | until Ctrl+C | Recording length in seconds |
| `--fps N` | 30 (15 for 4K) | Camera frame rate for all cameras |
| `--color-res` | `1080p` | `720p`, `1080p` or `4k` |
| `--mono-res` | `480p` | `480p` (native 640x480) or `400p` |
| `--pcl-every N` | 30 | Save a point cloud every N depth frames (`0` = never) |
| `--codec` | `h264` | `h264` or `h265` (on-device hardware encoder) |
| `--no-preview` | off | Record without the preview window |
| `--output DIR` | `recordings/YYYY-MM-DD_HH-MM-SS` | Output folder |

**Live parameters while recording.** With preview on, an **Info** window shows 5 pages;
press `p` to switch:

| Page | Contents |
| --- | --- |
| Recording | Output folder, elapsed time, frames / current FPS / dropped / sequence gaps per stream, point clouds, IMU samples, pending disk writes, file sizes, encoder settings (codec, profile, bitrate, keyframe interval) |
| Overview | Device, firmware, board (EEPROM) data, factory/user calibration, chip temperatures, CPU, memory, live IMU |
| Streams | Per stream: resolution, format, measured FPS, exposure, ISO, lens position, white balance, sensor mode, field of view, intrinsics, encoded packet size; depth fill; effective stereo settings |
| Cameras & sensor modes | Every sensor mode of each camera, stereo pair |
| Calibration | Intrinsics, distortion, FOV, extrinsics, baseline |

With `--no-preview`, a summary of the device, board, IMU, sensor modes and stereo pair is
printed to the console at startup. In both modes these parameters are also saved in
`session_info.json` (`board`, `cameras`, `stereo_pairs`, and the frame parameters of the
first and last frame of every stream).

**Stopping:** press **Ctrl+C** (or `q` in the preview window), or let `--duration` run out.
The recorder then stops the camera, finishes pending depth/PLY writes, closes every file,
creates the `.mp4` files and prints a summary: duration, frames, average FPS, dropped
frames and sequence gaps per stream, point-cloud count, and folder size.

Video packets are written whole as they arrive, so even if the process is killed the raw
`.h264`/`.h265` files stay playable up to the last frame.

If the camera stops sending data (device crash, cable pulled), the recorder notices within
5 s, saves everything recorded so far, marks the session `"status": "error: ..."` and exits
with code 3.

### Output files

| File | Contents |
| --- | --- |
| `color.mp4`, `left.mp4`, `right.mp4` | H.264/H.265 video from the on-device encoder, wrapped into MP4 **without re-encoding**, using the real device timestamps. Plays in VLC or any player |
| `color.h264`, `left.h264`, `right.h264` | The raw encoded streams (`.h265` with `--codec h265`). Kept as a backup; set `KEEP_RAW_BITSTREAM = False` to delete them after a successful MP4 conversion |
| `depth/depth_<seq>.png` | **Raw 16-bit depth in millimetres** (0 = no depth), lossless PNG, 640x360, aligned to the (undistorted) RGB camera. Load with `cv2.imread(path, cv2.IMREAD_UNCHANGED)` |
| `pointcloud/pcl_<seq>.ply` | Binary PLY, RGB-colored, in metres, camera frame (X right, Y down, Z forward). Saved every `--pcl-every` depth frames |
| `metadata.csv` | One row per frame per stream (`color`, `left`, `right`, `depth`): `frame_index` (= frame number in that stream's video), `sequence_number`, `device_timestamp_s`, `host_timestamp_s` (device time synced to the host clock), `host_receive_time` (wall clock), `exposure_us`, `iso`, `lens_position`, `color_temperature_k`, `measured_fps`, `file` (depth PNG / PLY written for that frame) |
| `system_stats.csv` | Every 1 s: chip temperatures (average, CSS, MSS, UPA, DSS), LeonOS/LeonRT CPU %, DDR / CMX / heap memory used and total, USB speed |
| `imu.csv` | Only if the camera has an IMU: accelerometer (m/s²) and gyroscope (rad/s) with their device timestamps, ~100 Hz |
| `calibration.json` | Full EEPROM calibration dump, plus a readable summary: intrinsics, distortion, FOV per camera, extrinsics between every pair of cameras (cm), stereo baseline, rectification rotations, IMU extrinsics, and the intrinsics of each recorded stream at its actual resolution (including the aligned depth) |
| `session_info.json` | Device info (name, MX ID, USB speed, sensors, IMU, bootloader), board (EEPROM) data, every camera's sensor modes, stereo pairs, first/last-frame parameters of each stream, depthai version, command line, start/end time, duration, all pipeline settings (resolutions, FPS, encoder settings, requested and effective stereo settings, IMU rate), frames, average FPS, dropped frames and sequence gaps per stream, point-cloud and IMU counts, MP4 conversion result, status |

**Dropped frames vs. sequence gaps.** "dropped" counts frames missing compared with the
requested FPS, found from gaps between device timestamps. "seq gaps" counts skipped sensor
sequence numbers. The two are normally equal. In 4K mode the IMX214 sensor runs at about
30 FPS regardless of the requested rate, and frames are skipped on purpose to reach about
15 FPS. Those skips show up as seq gaps, not drops.

### Hardware limits (measured on this camera)

* **Encoder budget:** all H.264/H.265 encoding combined is limited to 248.8 MPix/s, which is
  exactly 4K at 30 FPS. The recorder refuses settings that exceed it.
* **4K:** with both mono streams also encoded, 4K works up to **15 FPS**, which is the 4K
  default. At 20-28 FPS the 4K output silently delivers nothing, and 4K at 30 FPS plus the
  mono streams exceeds the encoder budget. In 4K mode the color stream actually arrives at
  about 18 FPS with irregular spacing; the MP4 keeps the real timestamps. 4K also needs
  larger on-device SIPP buffers for the stereo median filter, which the recorder sets
  automatically.
* At 720p and 1080p, every stream records at a steady 30 FPS with 0-1 dropped frames.

---

## 3. Playback: `oak_playback.py`

```powershell
python oak_playback.py recordings/sample_720p
python oak_playback.py recordings/2026-12-08_15-30-00 --speed 0.5
python oak_playback.py recordings/2026-12-08_15-30-00 --no-pointcloud
```

Plays `color.mp4` (or the raw `.h264`/`.h265`) in real time from the recorded device
timestamps. For each color frame it shows the depth frame closest in time (colorized, with
color bar, valid % and median distance), and an **info panel** with that frame's color and
depth rows from `metadata.csv`, the system stats, and the nearest IMU sample. The Open3D
window shows the most recent saved point cloud and follows playback.

| Key | Action |
| --- | --- |
| `space` | Pause / resume |
| `d` / `a` | Next / previous frame (pauses) |
| `+` / `-` | Play faster / slower |
| `]` / `[` | Next / previous saved point cloud. The video jumps to that moment |
| `r` | Restart |
| `q` / `Esc` | Quit |

`recordings/sample_720p` is an 8-second test recording (720p, H.265, 400p mono, a point
cloud every 15 frames) you can use to try playback.

---

## 4. Depth accuracy tests: `oak_accuracy_test.py`

```powershell
python oak_accuracy_test.py                 # DEFAULT preset, subpixel ON
python oak_accuracy_test.py --frames 60     # average more frames per measurement
python oak_accuracy_test.py --no-subpixel --preset ROBOTICS   # test the viewer/recorder settings
```

A live window (aligned color / depth / blend) where you set a measurement box (drag) or two
points (click), then press a key. Each measurement averages 30 depth frames, prints the
result, asks in the **console** for the true value (Enter = skip), and judges PASS/FAIL.

| Key | Test | What it measures | PASS if |
| --- | --- | --- | --- |
| `m` | **E1 distance** | Median depth in the box, plus noise over time, spread within the box, fill %, surface tilt | error ≤ 2% (≤ 3 m), 4% (≤ 5 m), 6% beyond |
| `w` | **E2 width** | 3D distance between points A and B | error ≤ max(10 mm per metre of distance, 2% of the length) |
| `p` | **E3 flatness** | Plane fit on the box: RMS / 99th-percentile deviation (single frame and 30-frame median), tilt, % of points on the plane | ≥ 90% of points on the plane, and single-frame RMS ≤ max(1% of distance, one disparity step) |

Other keys: `v` view, `c` clear points, `r` reset box, `q` quit and print the summary.

**How to do the tests**

1. **Target:** flat, matte and *textured* (poster, newspaper, carpet, printed checkerboard).
   Plain walls give no depth.
2. **E1:** face the target squarely (the tool warns if tilt > 5°). Measure from the camera's
   **front glass** to the surface with a tape measure. Repeat at 0.5, 1, 2, 3 and 4 m.
   With ≥ 2 distances the summary fits `measured = slope × true + offset`. The slope shows
   the scale error (calibration); the offset shows the reference-point difference (depth
   Z = 0 is inside the camera, a few mm behind the glass).
3. **E2:** put two marks a known distance apart (e.g. 500 mm) on a flat textured surface at
   about 1-2 m, and click exactly on them. Avoid object edges: their depth mixes foreground
   and background.
4. **E3:** put the box fully on a flat textured wall at 1 m and 2 m.

Output: `accuracy_results/<timestamp>/results.csv` (one row per measurement, all values),
plus for each measurement `mNN_color.png`, `mNN_depth_median16.png` and `mNN_points.ply`.
For E3 the PLY is colored by deviation from the plane: blue -20 mm, green 0, red +20 mm.
Open it in Open3D or MeshLab to see warping, such as bent edges.

The tool uses **subpixel on** by default. Without subpixel, one disparity step is about
30 mm at 1 m and about 470 mm at 4 m on this camera (7.5 cm baseline). With subpixel it is
8× finer.

---

## 5. Camera parameter report: `oak_device_info.py`

```powershell
python oak_device_info.py            # full report, about 10 s (starts the cameras for 4 s)
python oak_device_info.py --no-live  # static information only, no streaming
```

Prints a readable report and saves everything to `device_info/<MXID>_<timestamp>.json`:

| Section | Contents |
| --- | --- |
| 1. Device & firmware | Name, product, MX ID, platform, USB speed, protocol, bootloader, IMU firmware, depthai version |
| 2. Board (EEPROM) | Board name/revision, product, hardware configuration, manufacturing time, stereo flags |
| 3. Cameras & sensor modes | For each camera: sensor, native resolution, autofocus, supported types, and every sensor mode (resolution, FPS range, sensor area used) |
| 4. Stereo pairs | Left/right cameras and their calibrated baseline |
| 5. Calibration | Intrinsics, distortion, FOV, extrinsics, spec vs calibrated baseline, factory or user calibration |
| 6. Live stream parameters | Per stream: resolution, format, measured FPS, exposure, ISO, lens position, white balance, sensor mode, source FOV, frame intrinsics, depth fill, effective stereo settings |
| 7. IMU | Type, sample rate, accelerometer (with magnitude vs gravity), gyroscope |
| 8. System | Chip temperatures, LeonOS/LeonRT CPU, DDR/CMX/heap memory, sampled while streaming (idle with `--no-live`) |

---

## Notes and troubleshooting

* **Sparse depth?** Stereo depth needs texture. Plain walls, ceilings and glossy surfaces
  give little or no depth, and anything closer than `min_depth_mm` (20 cm; about 35 cm is
  the practical minimum for the OAK-D Lite without extended disparity) is invalid. Try
  `"extended_disparity": True` for close range, or another `"preset"` (`DEFAULT`,
  `HIGH_DETAIL`, `DENSITY`, ...) in the `STEREO` config.
* **Depth/point-cloud alignment:** depth is aligned to an *undistorted* 640x360 RGB output,
  and the point-cloud intrinsics come from that frame, so the RGB colors line up with the
  geometry.
* **No IMU:** most OAK-D Lite units have none. The scripts detect this at runtime: the
  viewer shows "no IMU on this unit" and the recorder doesn't create `imu.csv`.
  (The unit these scripts were tested on has a BMI270.)
* **Low FPS / "not on USB 3" warning:** use a USB 3 port and cable. Over USB 2 the
  bandwidth isn't enough for all streams at 30 FPS.
* **`[warning] VideoEncoder settings coherency check ...`** at startup is informational.
* `recordings/smoke-test*` and `recordings/2026-12-08_15-29-05` come from an earlier version
  of the recorder and use different file names, so `oak_playback.py` can't play them.
