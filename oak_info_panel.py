"""Info-panel pages shared by oak_live_viewer.py and oak_recorder.py.

Each page_* function returns a list of text lines; render() draws one page into an
image for cv2.imshow. Lines starting with "==" are drawn as section headers.
"""

from datetime import datetime

import cv2
import numpy as np

import oak_utils as U

STREAM_ORDER = ("color", "aligned", "left", "right", "depth", "disparity")


def render(titles, page, lines, width=880):
    """Draw page `page` (index into `titles`) with a header bar."""
    header = "Page {}/{}: {}    [p] next page    {}".format(
        page + 1, len(titles), titles[page], datetime.now().strftime("%H:%M:%S"))
    lines = [header, ""] + list(lines)
    img = np.full((16 + 18 * len(lines), width, 3), 30, np.uint8)
    cv2.rectangle(img, (0, 0), (width, 26), (70, 70, 70), -1)
    for i, text in enumerate(lines):
        color = ((255, 255, 255) if i == 0 else
                 (120, 220, 255) if text.startswith("==") else (235, 235, 235))
        cv2.putText(img, text, (10, 19 + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.47, color, 1,
                    cv2.LINE_AA)
    return img


def _mb(v):
    return (v or 0) / 1e6


def page_overview(info, board, s, imu_type, imu_latest, imu_rate, imu_count):
    """Device, firmware, board (EEPROM), live system stats, live IMU."""
    lines = [
        "== Device & firmware ==",
        "{} ({})   MX ID {}".format(info["name"], info["product"], info["mx_id"]),
        "platform {}   USB {}   depthai {}   bootloader {}".format(
            info["platform"], s["usb_speed"] if s else info["usb_speed"],
            info["depthai_version"], info["bootloader_version"]),
        "IMU {}   IMU firmware {}".format(info["imu_type"] or "none",
                                         info["imu_firmware"] or "-"),
        "== Board (EEPROM) ==",
        "board {} rev {}   product {}".format(board["board_name"], board["board_rev"],
                                              board["product_name"]),
        "hardware {}   board conf {}   manufactured {}".format(
            board["hardware_conf"], board["board_conf"], (board["batch_time"] or "-")[:10]),
        "calibration: {}   stereo uses {} baseline   distortion correction {}".format(
            "FACTORY" if board["calibration_is_factory"] else "USER (recalibrated)",
            "spec" if board["stereo_use_spec_translation"] else "calibrated",
            board["stereo_distortion_correction"]),
        "== System (live) ==",
    ]
    if not s:
        lines.append("waiting for first stats sample")
    else:
        lines += [
            "chip temp {} C   (CSS {}  MSS {}  UPA {}  DSS {})".format(
                s["chip_temp_avg_c"], s["chip_temp_css_c"], s["chip_temp_mss_c"],
                s["chip_temp_upa_c"], s["chip_temp_dss_c"]),
            "CPU  LeonOS (CSS) {}%   LeonRT (MSS) {}%".format(s["leon_css_cpu_pct"],
                                                             s["leon_mss_cpu_pct"]),
            "DDR {:.1f} / {:.1f} MB   CMX {:.0f} / {:.0f} KB".format(
                _mb(s["ddr_used_bytes"]), _mb(s["ddr_total_bytes"]),
                (s["cmx_used_bytes"] or 0) / 1024, (s["cmx_total_bytes"] or 0) / 1024),
            "heap  LeonOS {:.1f} / {:.1f} MB   LeonRT {:.1f} / {:.1f} MB".format(
                _mb(s["css_heap_used_bytes"]), _mb(s["css_heap_total_bytes"]),
                _mb(s["mss_heap_used_bytes"]), _mb(s["mss_heap_total_bytes"])),
        ]
    lines.append("== IMU (live) ==")
    if not imu_type:
        lines.append("no IMU on this unit")
    elif imu_latest is None:
        lines.append("{}: waiting for data".format(imu_type))
    else:
        a, g = imu_latest.acceleroMeter, imu_latest.gyroscope
        mag = float(np.linalg.norm([a.x, a.y, a.z]))
        lines += [
            "{}   {:.0f} samples/s   {} total".format(imu_type, imu_rate, imu_count),
            "accel [m/s2]  x {:+.3f}  y {:+.3f}  z {:+.3f}   |a| {:.3f} (gravity 9.81)".format(
                a.x, a.y, a.z, mag),
            "gyro [rad/s]  x {:+.4f}  y {:+.4f}  z {:+.4f}".format(g.x, g.y, g.z),
        ]
    return lines


def page_streams(fparams, fps, stereo_eff, preset, depth_fill=None, cam_state=None,
                 order=STREAM_ORDER):
    """Per-stream frame parameters, RGB control state, effective stereo settings."""
    lines = []
    for name in order:
        if name not in fps:
            continue
        fp = fparams.get(name)
        if fp is None:
            lines.append("== {} == no frames yet".format(name.upper()))
            continue
        fov, K = fp["source_fov_deg"], fp["intrinsics"]
        size = "{}x{}".format(fp["width"], fp["height"]) if fp["width"] else ""
        lines += [
            "== {} ==  {} {}   {:.1f} fps measured   seq {}".format(
                name.upper(), size, fp["type"] or "", fps[name].fps, fp["sequence_number"]),
            "  exposure {}   ISO {}   lens {}   WB {}   sensor temp {}".format(
                U.fmt(fp["exposure_us"], "{} us"), U.fmt(fp["iso"]),
                "{} (raw {:.3f})".format(fp["lens_position"], fp["lens_position_raw"])
                if fp["lens_position"] is not None and fp["lens_position_raw"] is not None
                else "n/a",
                U.fmt(fp["color_temperature_k"], "{} K"),
                U.fmt(fp["sensor_temperature_c"], "{:.1f} C")),
        ]
        if fp["source_size"][0] or fov["h"]:
            src = ("{}x{}".format(*fp["source_size"]) if fp["source_size"][0] else "n/a")
            lines.append("  sensor mode {}   source {}   FOV H {}  V {}  D {} deg".format(
                U.fmt(fp["sensor_mode"]), src,
                *(U.fmt(fov[k], "{:.1f}") for k in ("h", "v", "d"))))
        elif fp["sensor_mode"] is not None:
            lines.append("  sensor mode {}".format(fp["sensor_mode"]))
        if K:
            lines.append("  intrinsics fx {:.1f}  fy {:.1f}  cx {:.1f}  cy {:.1f}".format(
                K[0][0], K[1][1], K[0][2], K[1][2]))
        enc = fp.get("encoded")
        if enc:
            parts = ["  encoded {}".format(enc["profile"] or "")]
            if enc["frame_type"]:
                parts.append("{} frame".format(enc["frame_type"]))
            parts.append("{:.1f} KB this frame".format((enc["size_bytes"] or 0) / 1024))
            if enc["bitrate"]:
                parts.append("bitrate {} bps".format(enc["bitrate"]))
            if enc["quality"]:
                parts.append("quality {}".format(enc["quality"]))
            lines.append("   ".join(parts))
        if name == "depth" and depth_fill is not None:
            lines.append("  depth fill {:.1f}% of pixels".format(depth_fill))
    if cam_state is not None:
        lines += [
            "== RGB camera control ==",
            "auto-exposure {}   autofocus {}   (manual: exp {} us, ISO {}, lens {})".format(
                "on" if cam_state["ae"] else "OFF", "on" if cam_state["af"] else "OFF",
                cam_state["exp"], cam_state["iso"], cam_state["lens"]),
        ]
    if stereo_eff:
        lines += [
            "== Stereo (effective) ==",
            "preset {}   median {}   LR-check {} (thr {})   confidence {}".format(
                preset, stereo_eff["median_filter"], stereo_eff["lr_check"],
                stereo_eff["lr_check_threshold"], stereo_eff["confidence_threshold"]),
            "subpixel {} ({} bits)   extended {}   max disparity {}   range {}..{} mm".format(
                stereo_eff["subpixel"], stereo_eff["subpixel_fractional_bits"],
                stereo_eff["extended_disparity"], stereo_eff["max_disparity"],
                stereo_eff["min_depth_mm"], stereo_eff["max_depth_mm"]),
        ]
    return lines


def page_cameras(cams, pairs):
    """Every sensor mode of every camera, and the stereo pairs."""
    lines = []
    for c in cams:
        lines += [
            "== {} ({}) - {} ==".format(c["socket"], c["name"], c["sensor"]),
            "native {}x{}   autofocus {}   types {}   orientation {}".format(
                c["native_width"], c["native_height"], "yes" if c["has_autofocus"] else "no",
                ", ".join(c["supported_types"]), c["orientation"]),
            "  {:>11}  {:>12}  {:<6}  {}".format("mode", "fps range", "type", "sensor area used"),
        ]
        for m in c["sensor_modes"]:
            lines.append("  {:>11}  {:>12}  {:<6}  {}x{} at ({},{})".format(
                "{}x{}".format(m["width"], m["height"]),
                "{:.1f}-{:.1f}".format(m["min_fps"], m["max_fps"]), m["type"],
                m["fov_crop"][2], m["fov_crop"][3], m["fov_crop"][0], m["fov_crop"][1]))
    lines.append("== Stereo pairs ==")
    for pr in pairs:
        lines.append("{} + {}   baseline {} cm (calibrated){}".format(
            pr["left"], pr["right"], pr["baseline_cm"], "   vertical" if pr["vertical"] else ""))
    return lines


def page_calibration(calib_d):
    """Intrinsics, distortion, FOV, extrinsics, baseline."""
    lines = ["== Intrinsics / distortion / FOV (at calibration resolution) =="]
    lines += U.calibration_lines(calib_d)
    lines.append("distortion model: " + ", ".join(
        "{} {}".format(k, v["distortion_model"].split(".")[-1])
        for k, v in calib_d["cameras"].items()))
    lines.append("== Extrinsics (translation, cm) ==")
    for name in ("CAM_B_to_CAM_C", "CAM_A_to_CAM_B", "CAM_A_to_CAM_C"):
        ext = calib_d["extrinsics"].get(name)
        if ext:
            lines.append("{:<16} [{:+.3f}, {:+.3f}, {:+.3f}]".format(name, *ext["translation_cm"]))
    st = calib_d["stereo"]
    lines.append("== Stereo ==")
    lines.append("left {}  right {}   baseline calibrated {} cm".format(
        st["left_socket"].split(".")[-1], st["right_socket"].split(".")[-1],
        U.fmt(st["baseline_cm"], "{:.3f}")))
    return lines


def startup_summary(info, board, cams, pairs):
    """Compact text for the console (e.g. recorder with --no-preview)."""
    lines = [
        "Device: {} ({})  MX ID {}  {} over USB {}  depthai {}".format(
            info["name"], info["product"], info["mx_id"], info["platform"], info["usb_speed"],
            info["depthai_version"]),
        "Board:  {} rev {}  hardware {}  manufactured {}  calibration {}".format(
            board["board_name"], board["board_rev"], board["hardware_conf"],
            (board["batch_time"] or "-")[:10],
            "FACTORY" if board["calibration_is_factory"] else "USER"),
        "IMU:    {}".format("{} (firmware {})".format(info["imu_type"], info["imu_firmware"])
                            if info["imu_type"] else "none"),
    ]
    for c in cams:
        modes = ", ".join("{}x{}@{:.0f}".format(m["width"], m["height"], m["max_fps"])
                          for m in c["sensor_modes"])
        lines.append("{}:  {} {}x{}{}  modes: {}".format(
            c["socket"], c["sensor"], c["native_width"], c["native_height"],
            " AF" if c["has_autofocus"] else "", modes))
    for pr in pairs:
        lines.append("Stereo: {} + {}  baseline {} cm".format(pr["left"], pr["right"],
                                                               pr["baseline_cm"]))
    return lines
