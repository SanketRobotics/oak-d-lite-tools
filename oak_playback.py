"""Replay a recording made by oak_recorder.py.

Shows, synchronized by device timestamp:
  * the color video (color.mp4, or the raw .h264/.h265 if no MP4 exists)
  * the matching raw depth frame, colorized with a distance color bar
  * an info panel with that frame's metadata from metadata.csv, plus the nearest
    system_stats.csv row and IMU sample
  * the saved point clouds in an Open3D window (follows playback; [ / ] to step)

Run:  python oak_playback.py recordings/2026-12-08_15-30-00
"""

import argparse
import bisect
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import oak_utils as U

# ================================ CONFIG ====================================
DEFAULT_SPEED = 1.0             # 1.0 = real time (from device timestamps)
DEPTH_DISPLAY_SCALE = 2         # enlarge the 640x360 depth for viewing
FALLBACK_MIN_DEPTH_MM = 200     # used if session_info.json is missing
FALLBACK_MAX_DEPTH_MM = 10000
# ============================================================================

KEY_HELP = """
Playback controls (focus an OpenCV window):
  space     pause / resume
  d / a     next / previous frame (pauses)
  + / -     faster / slower playback
  ] / [     jump to next / previous saved point cloud (video seeks with it)
  r         restart from the beginning
  q / ESC   quit
"""


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class Recording:
    def __init__(self, root):
        self.root = root
        self.session = {}
        if (root / "session_info.json").exists():
            self.session = json.loads((root / "session_info.json").read_text(encoding="utf-8"))
        stereo = (self.session.get("settings") or {}).get("stereo_effective") or {}
        self.min_mm = stereo.get("min_depth_mm", FALLBACK_MIN_DEPTH_MM)
        self.max_mm = stereo.get("max_depth_mm", FALLBACK_MAX_DEPTH_MM)

        rows = read_csv(root / "metadata.csv")
        self.color = [r for r in rows if r["stream"] == "color"]
        self.depth = [r for r in rows if r["stream"] == "depth" and r.get("file")]
        self.color.sort(key=lambda r: int(r["frame_index"]))
        self.depth.sort(key=lambda r: to_float(r["device_timestamp_s"]) or 0)
        self.depth_ts = [to_float(r["device_timestamp_s"]) or 0 for r in self.depth]

        # point clouds referenced from depth rows ("depth/x.png;pointcloud/y.ply")
        self.clouds = []  # (device_ts, path)
        for r in self.depth:
            for part in r["file"].split(";"):
                if part.endswith(".ply") and (root / part).exists():
                    self.clouds.append((to_float(r["device_timestamp_s"]) or 0, root / part))
        if not self.clouds and (root / "pointcloud").exists():   # no metadata link: by name
            self.clouds = [(None, p) for p in sorted((root / "pointcloud").glob("*.ply"))]
        self.cloud_ts = [t for t, _ in self.clouds]

        self.stats = read_csv(root / "system_stats.csv")
        self.imu = read_csv(root / "imu.csv")
        self.imu_ts = [to_float(r["accel_device_timestamp_s"]) or 0 for r in self.imu]

    def nearest_depth(self, ts):
        return nearest_index(self.depth_ts, ts)

    def nearest_imu(self, ts):
        i = nearest_index(self.imu_ts, ts)
        return self.imu[i] if i is not None else None

    def stats_for(self, frac):
        """System stats are wall-clock based; pick by position in the recording."""
        if not self.stats:
            return None
        return self.stats[min(len(self.stats) - 1, int(frac * len(self.stats)))]

    def cloud_at(self, ts):
        """Index of the latest saved point cloud at or before ts."""
        if not self.clouds or self.cloud_ts[0] is None:
            return None
        i = bisect.bisect_right(self.cloud_ts, ts) - 1
        return max(i, 0)


def nearest_index(sorted_vals, x):
    if not sorted_vals or x is None:
        return None
    i = bisect.bisect_left(sorted_vals, x)
    if i == 0:
        return 0
    if i == len(sorted_vals):
        return len(sorted_vals) - 1
    return i if sorted_vals[i] - x < x - sorted_vals[i - 1] else i - 1


def open_video(root):
    for name in ("color.mp4", "color.h264", "color.h265"):
        path = root / name
        if path.exists():
            cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
            if cap.isOpened():
                return cap, path
    return None, None


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------
def info_panel(rec, idx, crow, drow, speed, paused, cloud_label):
    total = len(rec.color)
    t0 = to_float(rec.color[0]["device_timestamp_s"]) if rec.color else 0
    ts = to_float(crow["device_timestamp_s"]) if crow else None
    lines = [
        "== {} ==".format(rec.root.name),
        "frame {}/{}  t={}  speed x{:.2f}{}".format(
            idx + 1, total, U.fmt(ts - t0 if ts is not None and t0 is not None else None,
                                  "{:.3f}s"), speed, "  PAUSED" if paused else ""),
    ]
    for label, row in (("color", crow), ("depth", drow)):
        if row is None:
            lines.append("== {} == no data".format(label))
            continue
        lines += [
            "== {} ==".format(label),
            "seq {}  device ts {}s  host ts {}s".format(
                row["sequence_number"], row["device_timestamp_s"], row["host_timestamp_s"]),
            "received {}  measured fps {}".format(row["host_receive_time"], row["measured_fps"]),
            "exposure {} us  ISO {}  lens {}  WB {} K".format(
                row["exposure_us"] or "-", row["iso"] or "-", row["lens_position"] or "-",
                row["color_temperature_k"] or "-"),
        ]
        if label == "depth":
            lines.append("file {}".format(row["file"]))
    st = rec.stats_for(idx / max(1, total))
    if st:
        lines += ["== system ==",
                  "chip {} C  CSS {}%  MSS {}%  DDR {:.0f} MB  USB {}".format(
                      st["chip_temp_avg_c"], st["leon_css_cpu_pct"], st["leon_mss_cpu_pct"],
                      (to_float(st["ddr_used_bytes"]) or 0) / 1e6, st["usb_speed"])]
    imu = rec.nearest_imu(ts) if rec.imu else None
    if imu:
        lines += ["== IMU ==",
                  "accel {:+.2f} {:+.2f} {:+.2f} m/s2".format(
                      *(to_float(imu[k]) for k in ("accel_x", "accel_y", "accel_z"))),
                  "gyro  {:+.3f} {:+.3f} {:+.3f} rad/s".format(
                      *(to_float(imu[k]) for k in ("gyro_x", "gyro_y", "gyro_z")))]
    lines += ["== point cloud ==", cloud_label]
    img = np.full((14 + 19 * len(lines), 640, 3), 30, np.uint8)
    for i, t in enumerate(lines):
        col = (120, 220, 255) if t.startswith("==") else (235, 235, 235)
        cv2.putText(img, t, (8, 20 + 19 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1,
                    cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Replay an oak_recorder.py recording.")
    ap.add_argument("recording", type=Path, help="recording folder")
    ap.add_argument("--speed", type=float, default=DEFAULT_SPEED, help="playback speed factor")
    ap.add_argument("--no-pointcloud", action="store_true", help="don't open the Open3D window")
    args = ap.parse_args()

    root = args.recording
    if not root.is_dir():
        print("ERROR: {} is not a folder".format(root), file=sys.stderr)
        return 2
    rec = Recording(root)
    cap, video_path = open_video(root)
    if cap is None:
        print("ERROR: no playable color video (color.mp4/.h264/.h265) in {}".format(root),
              file=sys.stderr)
        return 2
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or len(rec.color)
    print("Recording: {}".format(root.resolve()))
    print("  video {} ({} frames), {} metadata rows, {} depth frames, {} point clouds, "
          "{} IMU samples".format(video_path.name, n_video, len(rec.color), len(rec.depth),
                                  len(rec.clouds), len(rec.imu)))
    if rec.session:
        print("  recorded {} for {} s, status {}".format(
            rec.session.get("start_time"), rec.session.get("duration_s"),
            rec.session.get("status", "n/a")))
    print(KEY_HELP)

    vis, pcd, o3d = None, None, None
    if rec.clouds and not args.no_pointcloud:
        import open3d as o3d
        vis = o3d.visualization.Visualizer()
        vis.create_window("Recorded point cloud", width=900, height=650)
        vis.get_render_option().point_size = 2.0
        vis.get_render_option().background_color = np.array([0.1, 0.1, 0.1])
        pcd = o3d.geometry.PointCloud()
    shown_cloud = None
    cloud_override = None       # set by [ / ] until playback moves past it

    idx = -1
    speed = args.speed
    paused = False
    frame = None
    seek_to = 0

    try:
        while True:
            # ---------- advance / seek video ----------
            step = None
            if seek_to is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, seek_to)
                idx = seek_to - 1
                seek_to = None
                step = 1
            elif not paused:
                step = 1
            if step:
                ok, img = cap.read()
                if not ok:
                    paused = True     # end of video: hold last frame
                    print("End of recording (r = restart, q = quit)")
                else:
                    idx += 1
                    frame = img
            if frame is None:
                break

            crow = rec.color[idx] if idx < len(rec.color) else None
            ts = to_float(crow["device_timestamp_s"]) if crow else None
            di = rec.nearest_depth(ts)
            drow = rec.depth[di] if di is not None else None

            if step:
                view = frame
                if view.shape[1] > 1280:   # keep 4K/1080p windows on screen
                    view = cv2.resize(view, (1280, int(view.shape[0] * 1280 / view.shape[1])))
                else:
                    view = view.copy()
                U.put_lines(view, [
                    "color {}x{}  frame {}  seq {}".format(
                        frame.shape[1], frame.shape[0], idx, crow["sequence_number"] if crow else "-"),
                    "exp {} us  ISO {}  lens {}  WB {} K".format(
                        *(crow[k] if crow else "-" for k in
                          ("exposure_us", "iso", "lens_position", "color_temperature_k"))),
                ], scale=0.55, line_h=22)
                cv2.imshow("Playback color", view)

                if drow is not None:
                    depth = cv2.imread(str(root / drow["file"].split(";")[0]), cv2.IMREAD_UNCHANGED)
                    if depth is not None:
                        dimg = U.colorize_depth(depth, rec.min_mm, rec.max_mm)
                        dimg = cv2.resize(dimg, None, fx=DEPTH_DISPLAY_SCALE,
                                          fy=DEPTH_DISPLAY_SCALE, interpolation=cv2.INTER_NEAREST)
                        valid = depth[depth > 0]
                        U.put_lines(dimg, [
                            "depth {}x{}  seq {}  dt to color {:+.1f} ms".format(
                                depth.shape[1], depth.shape[0], drow["sequence_number"],
                                1000 * ((to_float(drow["device_timestamp_s"]) or 0) - (ts or 0))),
                            "valid {:.0f}%  median {} mm".format(
                                100.0 * valid.size / depth.size,
                                int(np.median(valid)) if valid.size else "-"),
                        ])
                        bar = U.depth_colorbar(dimg.shape[0], rec.min_mm, rec.max_mm)
                        cv2.imshow("Playback depth", np.hstack([dimg, bar]))

            # ---------- point cloud ----------
            cloud_label = "none saved" if not rec.clouds else "-"
            if vis is not None:
                ci = cloud_override if cloud_override is not None else rec.cloud_at(ts)
                if ci is None:
                    ci = 0
                if ci != shown_cloud:
                    loaded = o3d.io.read_point_cloud(str(rec.clouds[ci][1]))
                    pcd.points, pcd.colors = loaded.points, loaded.colors
                    if shown_cloud is None:
                        vis.add_geometry(pcd)
                        ctr = vis.get_view_control()
                        ctr.set_front([0, 0, -1])
                        ctr.set_up([0, -1, 0])
                        ctr.set_lookat([0, 0, 1.5])
                        ctr.set_zoom(0.5)
                    else:
                        vis.update_geometry(pcd)
                    shown_cloud = ci
                cloud_label = "{}/{}  {}  ({} points)".format(
                    shown_cloud + 1, len(rec.clouds), rec.clouds[shown_cloud][1].name,
                    len(pcd.points))
                if not vis.poll_events():
                    vis.destroy_window()
                    vis = None
                else:
                    vis.update_renderer()

            cv2.imshow("Playback info", info_panel(rec, idx, crow, drow, speed, paused,
                                                   cloud_label))

            # ---------- timing & keys ----------
            delay = 30
            if not paused and idx + 1 < len(rec.color) and ts is not None:
                nxt = to_float(rec.color[idx + 1]["device_timestamp_s"])
                if nxt is not None:
                    delay = int(max(1, (nxt - ts) * 1000 / speed))
            key = cv2.waitKey(delay) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                paused = not paused
            elif key == ord("d"):
                paused, seek_to = True, min(idx + 1, n_video - 1)
                cloud_override = None
            elif key == ord("a"):
                paused, seek_to = True, max(idx - 1, 0)
                cloud_override = None
            elif key in (ord("+"), ord("=")):
                speed = min(speed * 2, 16)
            elif key in (ord("-"), ord("_")):
                speed = max(speed / 2, 1 / 16)
            elif key == ord("r"):
                seek_to, paused, cloud_override = 0, False, None
            elif key in (ord("]"), ord("[")) and rec.clouds:
                cur = shown_cloud if shown_cloud is not None else 0
                ci = min(cur + 1, len(rec.clouds) - 1) if key == ord("]") else max(cur - 1, 0)
                cloud_override = ci
                paused = True
                cts = rec.clouds[ci][0]
                if cts is not None and rec.color:   # seek video to the cloud's moment
                    cts_list = [to_float(r["device_timestamp_s"]) or 0 for r in rec.color]
                    seek_to = nearest_index(cts_list, cts)
                print("Point cloud {}/{}: {}".format(ci + 1, len(rec.clouds), rec.clouds[ci][1].name))
            # leave manual cloud selection once playback continues past it
            if not paused:
                cloud_override = None
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if vis is not None:
            vis.destroy_window()
    return 0


if __name__ == "__main__":
    sys.exit(main())
