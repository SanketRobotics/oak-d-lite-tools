"""Dump every parameter the OAK camera reports at start-up (DepthAI v3).

Prints a readable report and saves it all as JSON:
  1. Device & firmware      name, MX ID, USB speed, platform, bootloader, IMU firmware
  2. Board (EEPROM)         board/product name, revision, batch, hardware options
  3. Cameras & sensor modes per camera: sensor, native resolution, autofocus,
                            supported types, every sensor mode (resolution, FPS range, FOV crop)
  4. Stereo pairs           which cameras form the stereo pair, baseline
  5. Calibration            intrinsics, distortion, FOV, extrinsics, baseline, IMU extrinsics
  6. Live stream parameters starts the cameras for a few seconds and reports what each
                            frame carries: resolution, format, measured FPS, exposure,
                            ISO, lens position, color temperature, sensor temperature,
                            sensor mode, field of view, frame intrinsics, depth fill
  7. IMU                    type, firmware, live accel/gyro sample
  8. System                 chip temperatures, CPU load, memory (sampled while running)

Run:  python oak_device_info.py            (full report, ~10 s)
      python oak_device_info.py --no-live  (skip starting the cameras)
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import depthai as dai
import numpy as np

import oak_utils as U

# ================================ CONFIG ====================================
LIVE_SECONDS = 4.0               # how long to run the cameras for the live section
RGB_SIZE = (1920, 1080)
MONO_SIZE = (640, 480)
DEPTH_SIZE = (640, 360)
FPS = 30
OUTPUT_DIR = Path("device_info")
STEREO = {"preset": "DEFAULT", "median_filter": "KERNEL_7x7", "lr_check": True,
          "subpixel": True, "extended_disparity": False, "confidence_threshold": None,
          "min_depth_mm": 200, "max_depth_mm": 10000}
# ============================================================================


def s(v):
    """Enum / object -> short string."""
    return v.name if hasattr(v, "name") else str(v)


def section(title):
    print("\n" + "=" * 78 + "\n " + title + "\n" + "=" * 78)


def kv(key, value):
    print("  {:<28} {}".format(key, value))


# ----------------------------------------------------------------------------
def device_section(dev, imu_type):
    info = U.device_info(dev, imu_type)
    di = dev.getDeviceInfo()
    info.update({
        "protocol": s(di.protocol), "state": s(di.state),
        "connection_interfaces": [s(c) for c in U._safe(dev.getConnectionInterfaces, [])],
        "embedded_imu_firmware": str(U._safe(dev.getEmbeddedIMUFirmwareVersion, "")) or None,
        "emmc_size": U._safe(dev.getEmmcMemorySize),
    })
    section("1. DEVICE & FIRMWARE")
    for k in ("name", "product", "mx_id", "platform", "usb_speed", "protocol",
              "connection_interfaces", "bootloader_version", "depthai_version",
              "imu_type", "imu_firmware", "embedded_imu_firmware"):
        kv(k, info[k])
    return info


def board_section(dev, calib):
    board = U.board_info(dev, calib)
    section("2. BOARD (EEPROM)")
    for k, v in board.items():
        kv(k, v)
    return board


def cameras_section(dev):
    cams = U.camera_features(dev)
    section("3. CAMERAS & SENSOR MODES")
    for cam in cams:
        print("\n  {} ({}) - {}  native {}x{}  autofocus {}  orientation {}".format(
            cam["socket"], cam["name"], cam["sensor"], cam["native_width"],
            cam["native_height"], "yes" if cam["has_autofocus"] else "no", cam["orientation"]))
        print("    supported types: {}".format(", ".join(cam["supported_types"])))
        print("    sensor modes:   {:>11}  {:>13}  {:<6}  {}".format(
            "resolution", "fps range", "type", "sensor area used"))
        for c in cam["sensor_modes"]:
            print("                    {:>11}  {:>13}  {:<6}  {}x{} at ({},{})".format(
                "{}x{}".format(c["width"], c["height"]),
                "{:.1f}-{:.1f}".format(c["min_fps"], c["max_fps"]), c["type"],
                c["fov_crop"][2], c["fov_crop"][3], c["fov_crop"][0], c["fov_crop"][1]))
    return cams


def stereo_pairs_section(dev):
    pairs = U.stereo_pairs(dev)
    section("4. STEREO PAIRS")
    for p in pairs:
        kv("{} + {}".format(p["left"], p["right"]),
           "baseline {} cm (calibrated){}".format(p["baseline_cm"],
                                                 ", vertical" if p["vertical"] else ""))
    if not pairs:
        print("  none reported")
    return pairs


def calibration_section(calib, imu_type):
    cd = U.calibration_dict(calib)
    cd["stereo"]["baseline_spec_cm"] = U._safe(lambda: calib.getBaselineDistance(
        dai.CameraBoardSocket.CAM_C, dai.CameraBoardSocket.CAM_B, True))
    cd["stereo"]["baseline_calibrated_cm"] = U._safe(lambda: calib.getBaselineDistance(
        dai.CameraBoardSocket.CAM_C, dai.CameraBoardSocket.CAM_B, False))
    if imu_type:
        cd["imu_extrinsics_cam_a_to_imu"] = U._safe(
            lambda: calib.getCameraToImuExtrinsics(dai.CameraBoardSocket.CAM_A))
    section("5. CALIBRATION")
    for line in U.calibration_lines(cd):
        print("  " + line)
    kv("distortion model", ", ".join("{}={}".format(k, v["distortion_model"].split(".")[-1])
                                     for k, v in cd["cameras"].items()))
    kv("baseline spec / calibrated", "{:.3f} / {:.3f} cm".format(
        cd["stereo"]["baseline_spec_cm"] or 0, cd["stereo"]["baseline_calibrated_cm"] or 0))
    for name, ext in cd["extrinsics"].items():
        if name in ("CAM_B_to_CAM_C", "CAM_A_to_CAM_B", "CAM_A_to_CAM_C"):
            kv(name + " translation", "[{:+.3f}, {:+.3f}, {:+.3f}] cm".format(
                *ext["translation_cm"]))
    return cd


def system_section(dev, st=None, note=""):
    st = st or U.system_stats(dev)
    section("8. SYSTEM" + note)
    kv("chip temperature", "avg {} C (CSS {} / MSS {} / UPA {} / DSS {})".format(
        st["chip_temp_avg_c"], st["chip_temp_css_c"], st["chip_temp_mss_c"],
        st["chip_temp_upa_c"], st["chip_temp_dss_c"]))
    kv("CPU LeonOS / LeonRT", "{}% / {}%".format(st["leon_css_cpu_pct"], st["leon_mss_cpu_pct"]))
    kv("DDR used / total", "{:.1f} / {:.1f} MB".format((st["ddr_used_bytes"] or 0) / 1e6,
                                                       (st["ddr_total_bytes"] or 0) / 1e6))
    kv("CMX used / total", "{:.0f} / {:.0f} KB".format((st["cmx_used_bytes"] or 0) / 1024,
                                                       (st["cmx_total_bytes"] or 0) / 1024))
    kv("LeonOS heap used / total", "{:.1f} / {:.1f} MB".format(
        (st["css_heap_used_bytes"] or 0) / 1e6, (st["css_heap_total_bytes"] or 0) / 1e6))
    return st


# ----------------------------------------------------------------------------

def live_section(dev, imu_type):
    p = dai.Pipeline(dev)
    rgb = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    left = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    right = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    outs = {
        "color": rgb.requestOutput(RGB_SIZE, dai.ImgFrame.Type.NV12, fps=FPS),
        "left": left.requestOutput(MONO_SIZE, dai.ImgFrame.Type.GRAY8, fps=FPS),
        "right": right.requestOutput(MONO_SIZE, dai.ImgFrame.Type.GRAY8, fps=FPS),
    }
    align = rgb.requestOutput(DEPTH_SIZE, dai.ImgFrame.Type.BGR888i, fps=FPS,
                              enableUndistortion=True)
    stereo = p.create(dai.node.StereoDepth)
    U.configure_stereo(stereo, STEREO)
    outs["left"].link(stereo.left)
    outs["right"].link(stereo.right)
    align.link(stereo.inputAlignTo)
    qs = {k: o.createOutputQueue(maxSize=8, blocking=False) for k, o in outs.items()}
    align_q = align.createOutputQueue(maxSize=4, blocking=False)
    qs["depth"] = stereo.depth.createOutputQueue(maxSize=8, blocking=False)
    imu_q = None
    if imu_type:
        imu = p.create(dai.node.IMU)
        imu.enableIMUSensor([dai.IMUSensor.ACCELEROMETER_RAW, dai.IMUSensor.GYROSCOPE_RAW], 100)
        imu_q = imu.out.createOutputQueue(maxSize=50, blocking=False)
    stereo_eff = U.stereo_readback(stereo)

    p.start()
    fps = {k: U.FpsCounter(window=200) for k in qs}
    last, fills, imu_n, imu_last = {}, [], 0, None
    poller = U.StatsPoller(dev, 1.0)
    poller.start()
    t_end = time.monotonic() + LIVE_SECONDS
    while time.monotonic() < t_end:
        for k, q in qs.items():
            for m in q.tryGetAll():
                fps[k].add(U.frame_metadata(m)["device_ts_s"])
                last[k] = m
                if k == "depth":
                    fills.append(float((m.getFrame() > 0).mean()))
        align_q.tryGetAll()
        if imu_q is not None:
            for im in imu_q.tryGetAll():
                for pk in im.packets:
                    imu_n += 1
                    imu_last = pk
        time.sleep(0.003)
    poller.stop()
    live_stats = poller.latest
    p.stop()

    section("6. LIVE STREAM PARAMETERS ({:.0f} s run)".format(LIVE_SECONDS))
    live = {}
    for k in ("color", "left", "right", "depth"):
        if k not in last:
            print("  {}: no frames received".format(k))
            continue
        fp = U.frame_params(last[k])
        fp["measured_fps"] = round(fps[k].fps, 2)
        live[k] = fp
        print("\n  {}  {}x{} {}  measured {:.1f} fps  seq {}".format(
            k.upper(), fp["width"], fp["height"], fp["type"], fp["measured_fps"],
            fp["sequence_number"]))
        print("    exposure {}  ISO {}  lens {}  WB {}  sensor temp {}".format(
            U.fmt(fp["exposure_us"], "{} us"), U.fmt(fp["iso"]), U.fmt(fp["lens_position"]),
            U.fmt(fp["color_temperature_k"], "{} K"),
            U.fmt(fp["sensor_temperature_c"], "{:.1f} C")))
        fov = fp["source_fov_deg"]
        print("    sensor mode {}  source {}x{}  FOV H {} V {} D {}".format(
            U.fmt(fp["sensor_mode"]), *fp["source_size"],
            *(U.fmt(fov[a], "{:.1f}") for a in ("h", "v", "d"))))
        if fp["intrinsics"]:
            K = fp["intrinsics"]
            print("    frame intrinsics fx {:.1f} fy {:.1f} cx {:.1f} cy {:.1f}".format(
                K[0][0], K[1][1], K[0][2], K[1][2]))
    if fills:
        live["depth"]["fill_pct"] = round(100 * float(np.mean(fills)), 1)
        print("    depth fill {:.1f}% of pixels (depends on scene texture)".format(
            live["depth"]["fill_pct"]))
    live["stereo_effective"] = stereo_eff
    print("\n  STEREO (effective)  preset {}  {}".format(
        STEREO["preset"], "  ".join("{} {}".format(k, v) for k, v in stereo_eff.items())))

    section("7. IMU")
    if not imu_type:
        print("  no IMU on this unit")
        live["imu"] = None
    elif imu_last is None:
        print("  {}: no samples received".format(imu_type))
        live["imu"] = {"type": imu_type, "samples": 0}
    else:
        a, g = imu_last.acceleroMeter, imu_last.gyroscope
        live["imu"] = {"type": imu_type, "samples": imu_n,
                       "rate_hz": round(imu_n / LIVE_SECONDS, 1),
                       "accel_m_s2": [a.x, a.y, a.z], "gyro_rad_s": [g.x, g.y, g.z],
                       "accel_magnitude": float(np.linalg.norm([a.x, a.y, a.z]))}
        kv("type / samples", "{} / {} (~{:.0f} Hz)".format(imu_type, imu_n, imu_n / LIVE_SECONDS))
        kv("accel [m/s2]", "x {:+.3f} y {:+.3f} z {:+.3f}  |a| = {:.3f} (gravity 9.81)".format(
            a.x, a.y, a.z, live["imu"]["accel_magnitude"]))
        kv("gyro [rad/s]", "x {:+.4f} y {:+.4f} z {:+.4f}".format(g.x, g.y, g.z))
    live["system_while_streaming"] = live_stats
    return live


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Dump all OAK camera parameters at start-up.")
    ap.add_argument("--no-live", action="store_true", help="don't start the cameras")
    ap.add_argument("--output", type=Path, default=None, help="JSON output path")
    args = ap.parse_args()
    try:
        dev, imu_type = U.connect_device(verbose=False)
    except RuntimeError as e:
        print("ERROR: " + str(e), file=sys.stderr)
        return 2
    report = {"generated": datetime.now().isoformat(timespec="seconds")}
    try:
        calib = dev.readCalibration()
        report["device"] = device_section(dev, imu_type)
        report["board"] = board_section(dev, calib)
        report["cameras"] = cameras_section(dev)
        report["stereo_pairs"] = stereo_pairs_section(dev)
        report["calibration"] = calibration_section(calib, imu_type)
        report["calibration"]["is_factory"] = report["board"]["calibration_is_factory"]
        kv("calibration source", "factory" if report["calibration"]["is_factory"]
           else "user (re)calibration")
        if not args.no_live:
            report["live"] = live_section(dev, imu_type)
            report["system"] = system_section(
                dev, report["live"].get("system_while_streaming"), " (while streaming)")
        else:
            report["system"] = system_section(dev, note=" (idle)")
    finally:
        dev.close()
    out = args.output or OUTPUT_DIR / "{}_{}.json".format(
        report["device"]["mx_id"], datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("\nFull report saved: {}".format(out.resolve()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
