"""OAK-D Lite live viewer (DepthAI v3).

Shows every stream the camera provides, live, with per-stream parameters on screen:
  * Color (RGB), Left mono, Right mono
  * Depth (colorized, with color bar) - click a pixel to measure distance / XYZ
  * Disparity
  * Live RGB-colored 3D point cloud (Open3D window)
  * "Info" panel refreshed every 1 s, 4 pages (key p): Overview (device, board,
    system, IMU), Streams (per-stream frame parameters + stereo settings),
    Cameras & sensor modes, Calibration

Run:  python oak_live_viewer.py
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import depthai as dai
import numpy as np
import open3d as o3d

import oak_info_panel as P
import oak_utils as U

# ================================ CONFIG ====================================
FPS = 30
COLOR_SIZE = (1280, 720)       # RGB preview window resolution
DEPTH_SIZE = (640, 360)        # depth/disparity/point-cloud resolution (aligned to RGB, 16:9)
MONO_SIZE = (640, 480)         # OV7251 native resolution
DEPTH_DISPLAY_SCALE = 2        # depth window is upscaled by this factor for easier clicking

STEREO = {
    "preset": "ROBOTICS",          # DEFAULT, ROBOTICS, HIGH_DETAIL, FACE, DENSITY, ACCURACY, ...
    "median_filter": "KERNEL_7x7",  # MEDIAN_OFF, KERNEL_3x3, KERNEL_5x5, KERNEL_7x7
    "lr_check": True,
    "subpixel": False,
    "extended_disparity": False,   # True = better close range (min depth ~ half)
    "confidence_threshold": None,  # None = keep the preset value (~15). In DepthAI v3 a HIGHER
                                   # value is STRICTER (v2 was the opposite): 200 drops ~95% of depth
    "min_depth_mm": 200,
    "max_depth_mm": 10000,
}

POINT_CLOUD_STRIDE = 1         # use every Nth pixel for the live cloud (1 = full 640x360)
IMU_RATE_HZ = 100
SNAPSHOT_DIR = Path("snapshots")
INFO_REFRESH_S = 1.0

# Manual camera-control step sizes / limits (RGB camera)
EXPOSURE_LIMITS_US = (20, 33000)
ISO_LIMITS = (100, 1600)
FOCUS_STEP = 5
# ============================================================================

KEY_HELP = """
Keyboard controls (focus an OpenCV window first):
  q / ESC   quit
  s         save snapshot (color PNG, 16-bit depth PNG, aligned color PNG, .ply, intrinsics JSON)
  e         toggle RGB auto-exposure  (off = manual, starting from current values)
  i / k     RGB exposure time  + / -   (switches to manual exposure)
  o / l     RGB ISO            + / -   (switches to manual exposure)
  f         toggle RGB autofocus      (off = manual, starting from current lens position)
  . / ,     manual focus far / near   (lens position 0..255)
  c         clear the measured depth point
  p         next Info page (Overview / Streams / Cameras & sensor modes / Calibration)
Mouse: left-click the Depth window to measure distance (mm) and X, Y, Z at that pixel.
"""


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def build_pipeline(device, imu_type):
    p = dai.Pipeline(device)

    rgb = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    left = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    right = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)

    color_out = rgb.requestOutput(COLOR_SIZE, dai.ImgFrame.Type.BGR888i, fps=FPS)
    # Small, undistorted RGB output: depth is aligned to it and it colors the point cloud.
    align_out = rgb.requestOutput(DEPTH_SIZE, dai.ImgFrame.Type.BGR888i, fps=FPS,
                                  enableUndistortion=True)
    left_out = left.requestOutput(MONO_SIZE, dai.ImgFrame.Type.GRAY8, fps=FPS)
    right_out = right.requestOutput(MONO_SIZE, dai.ImgFrame.Type.GRAY8, fps=FPS)

    stereo = p.create(dai.node.StereoDepth)
    U.configure_stereo(stereo, STEREO)
    left_out.link(stereo.left)
    right_out.link(stereo.right)
    align_out.link(stereo.inputAlignTo)

    queues = {
        "color": color_out.createOutputQueue(maxSize=4, blocking=False),
        "aligned": align_out.createOutputQueue(maxSize=4, blocking=False),
        "left": left_out.createOutputQueue(maxSize=4, blocking=False),
        "right": right_out.createOutputQueue(maxSize=4, blocking=False),
        "depth": stereo.depth.createOutputQueue(maxSize=4, blocking=False),
        "disparity": stereo.disparity.createOutputQueue(maxSize=4, blocking=False),
    }
    control_q = rgb.inputControl.createInputQueue()

    imu_q = None
    if imu_type:
        imu = p.create(dai.node.IMU)
        imu.enableIMUSensor([dai.IMUSensor.ACCELEROMETER_RAW, dai.IMUSensor.GYROSCOPE_RAW],
                            IMU_RATE_HZ)
        imu.setBatchReportThreshold(1)
        imu.setMaxBatchReports(10)
        imu_q = imu.out.createOutputQueue(maxSize=50, blocking=False)
    return p, stereo, queues, control_q, imu_q


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------
def stream_overlay(name, msg_meta, fps, size, fp=None):
    m = msg_meta or {}
    lines = [
        "{}  {}x{}  {:.1f} fps (measured)".format(name, size[0], size[1], fps),
        "seq {}  t_dev {}".format(U.fmt(m.get("seq")), U.fmt(m.get("device_ts_s"), "{:.3f}s")),
        "exp {}  ISO {}".format(U.fmt(m.get("exposure_us"), "{} us"), U.fmt(m.get("iso"))),
        "lens {}  WB {}".format(U.fmt(m.get("lens_position")), U.fmt(m.get("color_temp_k"), "{} K")),
    ]
    if fp:
        fov = fp["source_fov_deg"]
        lines.append("mode {}  src {}x{}  FOV {}x{} deg".format(
            U.fmt(fp["sensor_mode"]), *fp["source_size"],
            U.fmt(fov["h"], "{:.1f}"), U.fmt(fov["v"], "{:.1f}")))
    return lines


INFO_PAGES = ("Overview", "Streams", "Cameras & sensor modes", "Calibration")


def disparity_to_color(disp):
    valid = disp > 0
    if not valid.any():
        return np.zeros(disp.shape + (3,), np.uint8), 0
    hi = float(np.percentile(disp[valid], 99)) or 1.0
    img = cv2.applyColorMap(np.clip(disp * (255.0 / hi), 0, 255).astype(np.uint8),
                            cv2.COLORMAP_JET)
    img[~valid] = 0
    return img, hi


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    try:
        device, imu_type = U.connect_device()
    except U.DeviceNotFoundError as e:
        print("ERROR: " + str(e), file=sys.stderr)
        return 2
    except RuntimeError as e:
        print("ERROR: could not open the OAK device: {}".format(e), file=sys.stderr)
        return 2

    print(KEY_HELP)
    pipeline = None
    vis = None
    stats_poller = None
    try:
        calib = device.readCalibration()
        info = U.device_info(device, imu_type)
        calib_d = U.calibration_dict(calib)
        board = U.board_info(device, calib)     # static data: read once, before streaming
        cams = U.camera_features(device)
        pairs = U.stereo_pairs(device)
        pipeline, stereo, queues, control_q, imu_q = build_pipeline(device, imu_type)
        stereo_eff = U.stereo_readback(stereo)
        pipeline.start()

        # ---- static part of the info panel (+ console printout once) ----
        static_lines = ["== Calibration =="] + U.calibration_lines(calib_d)
        static_lines += [
            "== Stereo settings ==",
            "preset {}  median {}  LR-check {} (thr {})".format(
                STEREO["preset"], stereo_eff["median_filter"], stereo_eff["lr_check"],
                stereo_eff["lr_check_threshold"]),
            "subpixel {}  extended {}  confidence {}".format(
                stereo_eff["subpixel"], stereo_eff["extended_disparity"],
                stereo_eff["confidence_threshold"]),
            "depth range {}..{} mm  depth size {}x{} aligned to RGB".format(
                stereo_eff["min_depth_mm"], stereo_eff["max_depth_mm"], *DEPTH_SIZE),
        ]
        print("\n".join(static_lines))

        # ---- state ----
        fps = {k: U.FpsCounter() for k in queues}
        meta = {}
        last = {}                        # latest numpy image per stream
        depth_K = None                   # intrinsics of the aligned depth frame
        click = {"pt": None}             # selected depth pixel (u, v)
        imu_latest = None
        imu_count = 0
        imu_count_at_refresh = 0
        last_msg = {}                    # latest ImgFrame per stream (for frame parameters)
        fparams = {}                     # frame parameters per stream, refreshed every 1 s
        info_page = 0
        cam_state = {"ae": True, "af": True, "exp": 10000, "iso": 400, "lens": 128}

        cv2.namedWindow("Depth", cv2.WINDOW_AUTOSIZE)

        def on_depth_mouse(event, x, y, flags, _):
            if event == cv2.EVENT_LBUTTONDOWN:
                u, v = x // DEPTH_DISPLAY_SCALE, y // DEPTH_DISPLAY_SCALE
                if u < DEPTH_SIZE[0] and v < DEPTH_SIZE[1]:
                    click["pt"] = (u, v)
                    report_click(print_it=True)

        def report_click(print_it=False):
            if click["pt"] is None or "depth" not in last or depth_K is None:
                return None
            u, v = click["pt"]
            z = int(last["depth"][v, u])
            if z == 0:
                text = "({},{}): no depth".format(u, v)
            else:
                X, Y, Z = U.pixel_to_xyz(u, v, z, depth_K)
                text = "({},{}): {} mm  X={:.0f} Y={:.0f} Z={:.0f} mm".format(u, v, z, X, Y, Z)
            if print_it:
                print("Depth click " + text)
            return text

        cv2.setMouseCallback("Depth", on_depth_mouse)

        # ---- Open3D live point cloud ----
        vis = o3d.visualization.Visualizer()
        vis.create_window("OAK-D Lite point cloud", width=960, height=720)
        vis.get_render_option().point_size = 2.0
        vis.get_render_option().background_color = np.array([0.1, 0.1, 0.1])
        pcd = o3d.geometry.PointCloud()
        pcd_added = False

        last_info = 0.0
        dynamic_lines = []
        stats_poller = U.StatsPoller(device, INFO_REFRESH_S)
        stats_poller.start()

        while True:
            # ---------- read all queues ----------
            new = set()
            for name, q in queues.items():
                msgs = q.tryGetAll()
                for m in msgs:
                    md = U.frame_metadata(m)
                    fps[name].add(md["device_ts_s"])
                if msgs:
                    m = msgs[-1]
                    meta[name] = U.frame_metadata(m)
                    last_msg[name] = m
                    last[name] = m.getCvFrame() if name in ("color", "aligned") else m.getFrame()
                    if name == "depth" and depth_K is None:
                        depth_K = U.frame_intrinsics(m, calib, "CAM_A", *DEPTH_SIZE)
                    new.add(name)
            if imu_q is not None:
                for imu_msg in imu_q.tryGetAll():
                    for pkt in imu_msg.packets:
                        imu_latest = pkt
                        imu_count += 1

            # ---------- 2D windows ----------
            if "color" in new:
                img = last["color"].copy()
                U.put_lines(img, stream_overlay("Color IMX214", meta["color"],
                                                fps["color"].fps, COLOR_SIZE,
                                                fparams.get("color")))
                cv2.imshow("Color (RGB)", img)
            for name, title in (("left", "Left mono"), ("right", "Right mono")):
                if name in new:
                    img = cv2.cvtColor(last[name], cv2.COLOR_GRAY2BGR)
                    U.put_lines(img, stream_overlay(title + " OV7251", meta[name],
                                                    fps[name].fps, MONO_SIZE,
                                                    fparams.get(name)), scale=0.45)
                    cv2.imshow(title, img)
            if "depth" in new:
                d = last["depth"]
                img = U.colorize_depth(d, STEREO["min_depth_mm"], STEREO["max_depth_mm"])
                img = cv2.resize(img, None, fx=DEPTH_DISPLAY_SCALE, fy=DEPTH_DISPLAY_SCALE,
                                 interpolation=cv2.INTER_NEAREST)
                valid = d[d > 0]
                lines = stream_overlay("Depth", meta["depth"], fps["depth"].fps, DEPTH_SIZE)
                lines.append("valid {:.0f}%  min {} max {} mm".format(
                    100.0 * valid.size / d.size,
                    U.fmt(int(valid.min()) if valid.size else None),
                    U.fmt(int(valid.max()) if valid.size else None)))
                click_text = report_click()
                if click_text:
                    u, v = click["pt"]
                    c = (u * DEPTH_DISPLAY_SCALE, v * DEPTH_DISPLAY_SCALE)
                    cv2.drawMarker(img, c, (255, 255, 255), cv2.MARKER_CROSS, 22, 2)
                    lines.append("Click " + click_text)
                else:
                    lines.append("Click a pixel to measure")
                U.put_lines(img, lines)
                bar = U.depth_colorbar(img.shape[0], STEREO["min_depth_mm"],
                                       STEREO["max_depth_mm"])
                cv2.imshow("Depth", np.hstack([img, bar]))
            if "disparity" in new:
                img, hi = disparity_to_color(last["disparity"])
                lines = stream_overlay("Disparity", meta["disparity"], fps["disparity"].fps,
                                       DEPTH_SIZE)
                lines.append("raw units, color scale 0..{:.0f}".format(hi))
                U.put_lines(img, lines, scale=0.45)
                cv2.imshow("Disparity", img)

            # ---------- point cloud ----------
            if "depth" in new and depth_K is not None:
                color_for_pc = last.get("aligned")
                pts, cols = U.depth_to_points(last["depth"], color_for_pc, depth_K,
                                              STEREO["min_depth_mm"], STEREO["max_depth_mm"],
                                              POINT_CLOUD_STRIDE)
                if len(pts):
                    pcd.points = o3d.utility.Vector3dVector(pts)
                    pcd.colors = o3d.utility.Vector3dVector(cols)
                    if not pcd_added:
                        vis.add_geometry(pcd)
                        ctr = vis.get_view_control()   # look along +Z, Y down (camera view)
                        ctr.set_front([0, 0, -1])
                        ctr.set_up([0, -1, 0])
                        ctr.set_lookat([0, 0, 1.5])
                        ctr.set_zoom(0.5)
                        pcd_added = True
                    else:
                        vis.update_geometry(pcd)
            if not vis.poll_events():
                print("Point-cloud window closed; quitting.")
                break
            vis.update_renderer()

            # ---------- info panel (every 1 s) ----------
            now = time.monotonic()
            if now - last_info >= INFO_REFRESH_S and stats_poller.latest is not None:
                dt = now - last_info if last_info else INFO_REFRESH_S
                last_info = now
                s = stats_poller.latest
                fparams = {k: U.frame_params(m) for k, m in last_msg.items()}
                depth_fill = (100.0 * float((last["depth"] > 0).mean())
                              if "depth" in last else None)
                imu_rate = (imu_count - imu_count_at_refresh) / dt
                imu_count_at_refresh = imu_count
                pages = [
                    P.page_overview(info, board, s, imu_type, imu_latest, imu_rate, imu_count),
                    P.page_streams(fparams, fps, stereo_eff, STEREO["preset"], depth_fill,
                                   cam_state),
                    P.page_cameras(cams, pairs),
                    P.page_calibration(calib_d),
                ]
                cv2.imshow("Info", P.render(INFO_PAGES, info_page, pages[info_page]))
                print("[{}] temp {} C | CSS {}% MSS {}% | DDR {:.0f} MB | fps {}".format(
                    datetime.now().strftime("%H:%M:%S"), s["chip_temp_avg_c"],
                    s["leon_css_cpu_pct"], s["leon_mss_cpu_pct"],
                    (s["ddr_used_bytes"] or 0) / 1e6,
                    " ".join("{}={:.1f}".format(k, fps[k].fps) for k in queues)))

            # ---------- keyboard ----------
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("s"):
                save_snapshot(last, pcd, depth_K, meta)
            elif key == ord("c"):
                click["pt"] = None
            elif key == ord("p") and last_info:
                info_page = (info_page + 1) % len(INFO_PAGES)
                cv2.imshow("Info", P.render(INFO_PAGES, info_page, pages[info_page]))
            elif key in (ord("e"), ord("i"), ord("k"), ord("o"), ord("l")):
                handle_exposure_key(key, cam_state, meta.get("color"), control_q)
            elif key in (ord("f"), ord("."), ord(",")):
                handle_focus_key(key, cam_state, meta.get("color"), control_q)
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        if stats_poller is not None:
            stats_poller.stop()
        cv2.destroyAllWindows()
        if vis is not None:
            vis.destroy_window()
        if pipeline is not None and pipeline.isRunning():
            pipeline.stop()
        device.close()


# ----------------------------------------------------------------------------
# Camera controls / snapshot
# ----------------------------------------------------------------------------
def handle_exposure_key(key, st, color_meta, control_q):
    ctrl = dai.CameraControl()
    if key == ord("e") and not st["ae"]:
        st["ae"] = True
        ctrl.setAutoExposureEnable()
    else:
        if st["ae"] and color_meta:
            # leaving auto mode: start from what AE is currently using
            st["exp"] = color_meta.get("exposure_us") or st["exp"]
            st["iso"] = color_meta.get("iso") or st["iso"]
        st["ae"] = False
        if key == ord("i"):
            st["exp"] = int(st["exp"] * 1.25)
        elif key == ord("k"):
            st["exp"] = int(st["exp"] / 1.25)
        elif key == ord("o"):
            st["iso"] = int(st["iso"] * 1.25)
        elif key == ord("l"):
            st["iso"] = int(st["iso"] / 1.25)
        st["exp"] = int(np.clip(st["exp"], *EXPOSURE_LIMITS_US))
        st["iso"] = int(np.clip(st["iso"], *ISO_LIMITS))
        ctrl.setManualExposure(st["exp"], st["iso"])
    control_q.send(ctrl)
    print("RGB exposure: " + ("AUTO" if st["ae"] else
                              "manual {} us, ISO {}".format(st["exp"], st["iso"])))


def handle_focus_key(key, st, color_meta, control_q):
    ctrl = dai.CameraControl()
    if key == ord("f") and not st["af"]:
        st["af"] = True
        ctrl.setAutoFocusMode(dai.CameraControl.AutoFocusMode.CONTINUOUS_VIDEO)
    else:
        if st["af"] and color_meta and color_meta.get("lens_position") is not None:
            st["lens"] = color_meta["lens_position"]
        st["af"] = False
        if key == ord("."):
            st["lens"] += FOCUS_STEP
        elif key == ord(","):
            st["lens"] -= FOCUS_STEP
        st["lens"] = int(np.clip(st["lens"], 0, 255))
        ctrl.setAutoFocusMode(dai.CameraControl.AutoFocusMode.OFF)
        ctrl.setManualFocus(st["lens"])
    control_q.send(ctrl)
    print("RGB focus: " + ("AUTO (continuous)" if st["af"] else
                           "manual lens position {}".format(st["lens"])))


def save_snapshot(last, pcd, depth_K, meta):
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    saved = []
    if "color" in last:
        path = SNAPSHOT_DIR / "{}_color.png".format(stamp)
        cv2.imwrite(str(path), last["color"])
        saved.append(path.name)
    if "aligned" in last:
        path = SNAPSHOT_DIR / "{}_color_aligned.png".format(stamp)
        cv2.imwrite(str(path), last["aligned"])
        saved.append(path.name)
    if "depth" in last:
        path = SNAPSHOT_DIR / "{}_depth16.png".format(stamp)
        cv2.imwrite(str(path), last["depth"])  # uint16, millimetres
        saved.append(path.name)
    if len(pcd.points):
        path = SNAPSHOT_DIR / "{}_pointcloud.ply".format(stamp)
        o3d.io.write_point_cloud(str(path), pcd)
        saved.append(path.name)
    with (SNAPSHOT_DIR / "{}_info.json".format(stamp)).open("w") as f:
        json.dump({"depth_intrinsics": depth_K, "depth_units": "mm",
                   "pointcloud_units": "m, camera frame (X right, Y down, Z forward)",
                   "metadata": meta}, f, indent=2)
    print("Snapshot saved in {}: {}".format(SNAPSHOT_DIR.resolve(), ", ".join(saved)))


if __name__ == "__main__":
    sys.exit(main())
