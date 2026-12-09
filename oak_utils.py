"""Shared helpers for the OAK-D Lite scripts (DepthAI v3 API only).

Used by oak_live_viewer.py, oak_recorder.py and oak_playback.py so that device
discovery, calibration dumps, frame metadata, FPS measurement, depth
colorization and point-cloud generation behave identically in all three.
"""

import math
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

try:
    import depthai as dai
except ImportError:  # playback works without depthai installed
    dai = None


CAMERA_SOCKETS = ("CAM_A", "CAM_B", "CAM_C")  # RGB, left mono, right mono
CAMERA_LABELS = {"CAM_A": "RGB", "CAM_B": "Left", "CAM_C": "Right"}


# --------------------------------------------------------------------------
# Device discovery / info
# --------------------------------------------------------------------------
class DeviceNotFoundError(RuntimeError):
    pass


def _safe(fn, default=None):
    """Call fn() and swallow errors from features this unit/firmware lacks."""
    try:
        return fn()
    except Exception:  # noqa: BLE001 - optional device features vary per unit
        return default


def connect_device(verbose=True):
    """Open the first available OAK device. Returns (device, imu_type or '')."""
    devices = dai.Device.getAllAvailableDevices()
    if not devices:
        raise DeviceNotFoundError(
            "No OAK/DepthAI device found.\n"
            "  - Check the USB cable (use a USB 3 data cable, not charge-only).\n"
            "  - Plug directly into a USB 3 port (blue), not a hub.\n"
            "  - Close any other program that is using the camera.\n"
            "  - On Windows, check Device Manager for 'Movidius MyriadX'."
        )
    device = dai.Device(devices[0])
    imu_type = _safe(device.getConnectedIMU, "") or ""
    # Some firmwares report "NONE" instead of an empty string.
    if imu_type.upper() in ("NONE", "NO_IMU"):
        imu_type = ""
    if verbose:
        info = device_info(device, imu_type)
        print("Connected: {name} ({product}) | MX ID {mx_id} | USB {usb_speed}".format(**info))
        print("  Sensors: {}".format(
            ", ".join("{}={}".format(k, v) for k, v in sorted(info["camera_sensors"].items()))))
        print("  IMU: {}".format(imu_type or "not present - IMU features disabled"))
        if info["usb_speed"] not in ("SUPER", "SUPER_PLUS"):
            print("  WARNING: not on USB 3; expect lower frame rates.")
    return device, imu_type


def device_info(device, imu_type=""):
    sensors = _safe(device.getCameraSensorNames, {}) or {}
    usb = _safe(device.getUsbSpeed)
    return {
        "name": _safe(device.getDeviceName, "") or "OAK device",
        "product": _safe(device.getProductName, "") or "",
        "mx_id": _safe(device.getDeviceId, "") or "",
        "usb_speed": usb.name if hasattr(usb, "name") else str(usb),
        "platform": _safe(device.getPlatformAsString, "") or "",
        "bootloader_version": str(_safe(device.getBootloaderVersion, None) or "n/a (USB boot)"),
        "depthai_version": dai.__version__,
        "imu_type": imu_type or None,
        "imu_firmware": str(_safe(device.getIMUFirmwareVersion, "")) if imu_type else None,
        "camera_sensors": {s.name: n for s, n in sensors.items()},
    }


def _name(v):
    """Enum / object -> short string."""
    return v.name if hasattr(v, "name") else str(v)


def board_info(device, calib=None):
    """Board data from the EEPROM, plus whether the active calibration is the factory one."""
    calib = calib or device.readCalibration()
    e = calib.getEepromData()
    bt = getattr(e, "batchTime", 0)
    return {
        "board_name": e.boardName, "board_rev": e.boardRev, "product_name": e.productName,
        "device_name": e.deviceName, "board_conf": e.boardConf, "board_custom": e.boardCustom,
        "hardware_conf": e.hardwareConf, "board_options": e.boardOptions,
        "batch_name": e.batchName,
        "batch_time": datetime.fromtimestamp(bt).isoformat() if bt else None,
        "eeprom_version": e.version,
        "stereo_use_spec_translation": e.stereoUseSpecTranslation,
        "stereo_distortion_correction": e.stereoEnableDistortionCorrection,
        "calibration_is_factory": _safe(
            lambda: calib.eepromToJson() == device.readFactoryCalibration().eepromToJson()),
    }


def camera_features(device):
    """Per camera: sensor, native size, autofocus, supported types, all sensor modes."""
    cams = []
    for f in sorted(_safe(device.getConnectedCameraFeatures, []), key=lambda x: _name(x.socket)):
        cams.append({
            "socket": _name(f.socket), "sensor": f.sensorName, "name": f.name,
            "native_width": f.width, "native_height": f.height,
            "orientation": _name(f.orientation),
            "supported_types": [_name(t) for t in f.supportedTypes],
            "has_autofocus": f.hasAutofocus, "has_autofocus_ic": f.hasAutofocusIC,
            "calibration_resolution": _safe(lambda: [f.calibrationResolution.width,
                                                     f.calibrationResolution.height]),
            "sensor_modes": [{
                "width": c.width, "height": c.height, "min_fps": round(c.minFps, 2),
                "max_fps": round(c.maxFps, 2), "type": _name(c.type),
                "fov_crop": [int(c.fov.x), int(c.fov.y), int(c.fov.width), int(c.fov.height)],
                "hdr": bool(c.hdr), "hfr": bool(c.hfr)} for c in f.configs],
        })
    return cams


def stereo_pairs(device):
    return [{"left": _name(p.left), "right": _name(p.right), "baseline_cm": round(p.baseline, 3),
             "vertical": bool(p.isVertical)} for p in _safe(device.getAvailableStereoPairs, [])]


def frame_params(m):
    """Everything a single ImgFrame / EncodedFrame reports (metadata, sensor mode, FOV,
    intrinsics; for encoded video also codec profile, frame type, size, bitrate)."""
    md = frame_metadata(m)
    K = _safe(lambda: m.getTransformation().getIntrinsicMatrix())
    if K is not None and not K[0][0]:
        K = None
    ftype = _safe(m.getType)
    out = {
        "width": _safe(m.getWidth), "height": _safe(m.getHeight),
        "type": _name(ftype) if ftype is not None else None,
        "sequence_number": md["seq"], "device_timestamp_s": md["device_ts_s"],
        "exposure_us": md["exposure_us"], "iso": md["iso"],
        "lens_position": md["lens_position"],
        "lens_position_raw": _safe(m.getLensPositionRaw),
        "color_temperature_k": md["color_temp_k"],
        "sensor_temperature_c": _safe(m.getSensorTemperature),
        "sensor_mode": _safe(m.getSensorMode),
        "source_size": [_safe(m.getSourceWidth), _safe(m.getSourceHeight)],
        "source_fov_deg": {"h": _safe(m.getSourceHFov), "v": _safe(m.getSourceVFov),
                           "d": _safe(m.getSourceDFov)},
        "intrinsics": [[round(float(x), 3) for x in row] for row in K] if K else None,
    }
    if out["type"] == "BITSTREAM":
        # VideoEncoder.bitstream output: an ImgFrame whose "width" is the packet size in
        # bytes - picture size / source size are not meaningful here, so drop them.
        out["width"] = out["height"] = None
        out["source_size"] = [None, None]
        out["encoded"] = {"profile": None, "frame_type": None,
                          "size_bytes": _safe(lambda: len(m.getData())),
                          "bitrate": None, "quality": None, "lossless": None}
    elif hasattr(m, "getFrameType"):          # EncodedFrame (H.264/H.265/MJPEG packet)
        out["encoded"] = {
            "profile": _name(_safe(m.getProfile, "")),
            "frame_type": _name(_safe(m.getFrameType, "")),
            "size_bytes": _safe(lambda: len(m.getData())),
            "bitrate": _safe(m.getBitrate), "quality": _safe(m.getQuality),
            "lossless": _safe(m.getLossless),
        }
    return out


def system_stats(device):
    """Chip temperature, Leon CPU usage and memory usage (flat dict)."""
    temp = _safe(device.getChipTemperature)
    css = _safe(device.getLeonCssCpuUsage)
    mss = _safe(device.getLeonMssCpuUsage)
    ddr = _safe(device.getDdrMemoryUsage)
    cmx = _safe(device.getCmxMemoryUsage)
    css_heap = _safe(device.getLeonCssHeapUsage)
    mss_heap = _safe(device.getLeonMssHeapUsage)
    usb = _safe(device.getUsbSpeed)

    def pct(v):
        return round(v.average * 100.0, 2) if v is not None else None

    def mem(v, field):
        return getattr(v, field, None) if v is not None else None

    return {
        "chip_temp_avg_c": round(temp.average, 2) if temp else None,
        "chip_temp_css_c": round(temp.css, 2) if temp else None,
        "chip_temp_mss_c": round(temp.mss, 2) if temp else None,
        "chip_temp_upa_c": round(temp.upa, 2) if temp else None,
        "chip_temp_dss_c": round(temp.dss, 2) if temp else None,
        "leon_css_cpu_pct": pct(css),
        "leon_mss_cpu_pct": pct(mss),
        "ddr_used_bytes": mem(ddr, "used"),
        "ddr_total_bytes": mem(ddr, "total"),
        "cmx_used_bytes": mem(cmx, "used"),
        "cmx_total_bytes": mem(cmx, "total"),
        "css_heap_used_bytes": mem(css_heap, "used"),
        "css_heap_total_bytes": mem(css_heap, "total"),
        "mss_heap_used_bytes": mem(mss_heap, "used"),
        "mss_heap_total_bytes": mem(mss_heap, "total"),
        "usb_speed": usb.name if hasattr(usb, "name") else str(usb),
    }


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------
def _socket(name):
    return getattr(dai.CameraBoardSocket, name)


def calibration_dict(calib, connected_sockets=CAMERA_SOCKETS):
    """Readable calibration: intrinsics/distortion/FOV per camera, extrinsics, baseline."""
    out = {"cameras": {}, "extrinsics": {}, "stereo": {}}
    for name in connected_sockets:
        sock = _socket(name)
        entry = {"label": CAMERA_LABELS.get(name, name)}
        default = _safe(lambda: calib.getDefaultIntrinsics(sock))
        if default:
            K, w, h = default
            fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
            entry.update({
                "calib_width": w, "calib_height": h,
                "intrinsic_matrix": K, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                "hfov_deg": math.degrees(2 * math.atan(w / (2 * fx))),
                "vfov_deg": math.degrees(2 * math.atan(h / (2 * fy))),
            })
        entry["fov_spec_deg"] = _safe(lambda: calib.getFov(sock))
        entry["distortion_model"] = str(_safe(lambda: calib.getDistortionModel(sock), ""))
        entry["distortion_coeffs"] = _safe(lambda: calib.getDistortionCoefficients(sock))
        entry["lens_position"] = _safe(lambda: calib.getLensPosition(sock))
        out["cameras"][name] = entry
    # Extrinsics between every ordered pair of cameras (translation in cm).
    for a in connected_sockets:
        for b in connected_sockets:
            if a == b:
                continue
            ext = _safe(lambda: calib.getCameraExtrinsics(_socket(a), _socket(b)))
            if ext is not None:
                out["extrinsics"]["{}_to_{}".format(a, b)] = {
                    "matrix_4x4_translation_cm": ext,
                    "rotation": [row[:3] for row in ext[:3]],
                    "translation_cm": [row[3] for row in ext[:3]],
                }
    out["stereo"]["left_socket"] = str(_safe(lambda: calib.getStereoLeftCameraId(), ""))
    out["stereo"]["right_socket"] = str(_safe(lambda: calib.getStereoRightCameraId(), ""))
    # calibrated baseline (useSpecTranslation=False); the spec value is exactly 7.5 cm
    out["stereo"]["baseline_cm"] = _safe(
        lambda: calib.getBaselineDistance(_socket("CAM_C"), _socket("CAM_B"), False))
    out["stereo"]["left_rectification_rotation"] = _safe(calib.getStereoLeftRectificationRotation)
    out["stereo"]["right_rectification_rotation"] = _safe(calib.getStereoRightRectificationRotation)
    return out


def calibration_lines(calib_d):
    """Human-readable lines for console / info panel."""
    lines = []
    for name, c in calib_d["cameras"].items():
        if "fx" not in c:
            lines.append("{} ({}): no calibration".format(c["label"], name))
            continue
        lines.append("{} ({}) @{}x{}: fx={:.1f} fy={:.1f} cx={:.1f} cy={:.1f}".format(
            c["label"], name, c["calib_width"], c["calib_height"], c["fx"], c["fy"], c["cx"], c["cy"]))
        fov_spec = c.get("fov_spec_deg")
        lines.append("    FOV H={:.1f} V={:.1f} deg (spec {})".format(
            c["hfov_deg"], c["vfov_deg"], "{:.1f}".format(fov_spec) if fov_spec else "n/a"))
        d = c.get("distortion_coeffs") or []
        lines.append("    dist k1..k3,p1,p2: " + " ".join("{:+.4f}".format(v) for v in
                     [d[i] for i in (0, 1, 4, 2, 3) if i < len(d)]))
    b = calib_d["stereo"].get("baseline_cm")
    lines.append("Stereo baseline: {} cm (calibrated)".format("{:.3f}".format(b) if b else "n/a"))
    return lines


# --------------------------------------------------------------------------
# Stereo configuration (shared so viewer & recorder use identical settings)
# --------------------------------------------------------------------------
def configure_stereo(stereo, s):
    """Apply a settings dict to a StereoDepth node (call before pipeline start)."""
    stereo.setDefaultProfilePreset(getattr(dai.node.StereoDepth.PresetMode, s["preset"]))
    cfg = stereo.initialConfig
    cfg.setDepthUnit(dai.LengthUnit.MILLIMETER)
    cfg.setMedianFilter(getattr(dai.MedianFilter, s["median_filter"]))
    cfg.setLeftRightCheck(s["lr_check"])
    cfg.setSubpixel(s["subpixel"])
    cfg.setExtendedDisparity(s["extended_disparity"])
    # DepthAI v3: higher confidence threshold = STRICTER (opposite of v2). The presets use
    # ~15; v2-style values like 200 discard ~95% of valid depth. None keeps the preset value.
    if s.get("confidence_threshold") is not None:
        cfg.setConfidenceThreshold(s["confidence_threshold"])
    cfg.postProcessing.thresholdFilter.minRange = s["min_depth_mm"]
    cfg.postProcessing.thresholdFilter.maxRange = s["max_depth_mm"]


def stereo_readback(stereo):
    """Read the effective stereo config back from the node (after preset + overrides)."""
    cfg = stereo.initialConfig
    thr = cfg.postProcessing.thresholdFilter
    return {
        "median_filter": str(cfg.getMedianFilter()).split(".")[-1],
        "lr_check": cfg.getLeftRightCheck(),
        "lr_check_threshold": cfg.getLeftRightCheckThreshold(),
        "subpixel": cfg.getSubpixel(),
        "subpixel_fractional_bits": cfg.getSubpixelFractionalBits(),
        "extended_disparity": cfg.getExtendedDisparity(),
        "confidence_threshold": cfg.getConfidenceThreshold(),
        "max_disparity": cfg.getMaxDisparity(),
        "min_depth_mm": thr.minRange,
        "max_depth_mm": thr.maxRange,
    }


# --------------------------------------------------------------------------
# Per-frame metadata & FPS
# --------------------------------------------------------------------------
def frame_metadata(msg):
    """Extract camera metadata from an ImgFrame / EncodedFrame (None if not provided)."""
    exp = _safe(msg.getExposureTime)
    lens = _safe(msg.getLensPosition)
    ct = _safe(msg.getColorTemperature)
    iso = _safe(msg.getSensitivity)
    ts_dev = _safe(msg.getTimestampDevice)
    ts_host = _safe(msg.getTimestamp)
    return {
        "seq": _safe(msg.getSequenceNum),
        "device_ts_s": ts_dev.total_seconds() if ts_dev is not None else None,
        "host_synced_ts_s": ts_host.total_seconds() if ts_host is not None else None,
        "exposure_us": int(exp.total_seconds() * 1e6) if exp is not None else None,
        "iso": iso if iso else None,
        # Mono (fixed-focus) cameras report -1; RGB AF reports 0..255.
        "lens_position": lens if (lens is not None and lens >= 0) else None,
        "color_temp_k": ct if ct else None,
    }


class FpsCounter:
    """Measured FPS from device timestamps over a sliding window."""

    def __init__(self, window=30):
        self.ts = deque(maxlen=window)

    def add(self, ts_s):
        if ts_s is not None and (not self.ts or ts_s > self.ts[-1]):
            self.ts.append(ts_s)

    @property
    def fps(self):
        if len(self.ts) < 2:
            return 0.0
        span = self.ts[-1] - self.ts[0]
        return (len(self.ts) - 1) / span if span > 0 else 0.0


class SeqTracker:
    """Frame count, measured average FPS and dropped frames for one stream.

    dropped   = frames missing relative to the *requested* FPS, from device-timestamp
                gaps (a gap of ~3 frame periods = 2 dropped frames).
    seq_gaps  = gaps in sensor sequence numbers. Usually equal to `dropped`, but larger
                when the sensor runs faster than requested and frames are skipped on
                purpose (e.g. IMX214 in 4K mode).
    """

    def __init__(self, nominal_fps=None):
        self.period = 1.0 / nominal_fps if nominal_fps else None
        self.count = 0
        self.dropped = 0
        self.seq_gaps = 0
        self.last_seq = None
        self.first_ts = None
        self.last_ts = None

    def add(self, seq, ts_s=None):
        if seq is not None:
            if self.last_seq is not None and seq > self.last_seq + 1:
                self.seq_gaps += seq - self.last_seq - 1
            self.last_seq = seq
        if ts_s is not None:
            if self.first_ts is None:
                self.first_ts = ts_s
            elif self.period and ts_s - self.last_ts > 1.5 * self.period:
                self.dropped += int(round((ts_s - self.last_ts) / self.period)) - 1
            self.last_ts = ts_s
        self.count += 1

    @property
    def avg_fps(self):
        if self.count < 2 or self.first_ts is None or self.last_ts <= self.first_ts:
            return 0.0
        return (self.count - 1) / (self.last_ts - self.first_ts)


def fmt(v, spec="{}", none="n/a"):
    return none if v is None else spec.format(v)


# --------------------------------------------------------------------------
# Visualization helpers
# --------------------------------------------------------------------------
def put_lines(img, lines, origin=(8, 20), scale=0.5, line_h=19, color=(255, 255, 255)):
    """Draw outlined text lines (readable on any background)."""
    x, y = origin
    for i, text in enumerate(lines):
        p = (x, y + i * line_h)
        cv2.putText(img, text, p, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, p, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return img


def colorize_depth(depth_mm, min_mm, max_mm):
    """uint16 depth (mm) -> BGR image (near=red, far=blue, invalid=black)."""
    d = np.clip(depth_mm.astype(np.float32), min_mm, max_mm)
    scaled = ((d - min_mm) * (255.0 / max(1, max_mm - min_mm))).astype(np.uint8)
    img = cv2.applyColorMap(255 - scaled, cv2.COLORMAP_TURBO)
    img[depth_mm == 0] = 0
    return img


def depth_colorbar(height, min_mm, max_mm, width=70, ticks=6):
    """Vertical color bar matching colorize_depth, labelled in metres."""
    bar = np.zeros((height, width, 3), np.uint8)
    grad = np.linspace(0, 255, height).astype(np.uint8).reshape(-1, 1)  # top = near
    colors = cv2.applyColorMap(255 - grad, cv2.COLORMAP_TURBO)
    bar[:, :18] = colors.reshape(height, 1, 3)
    for i in range(ticks):
        frac = i / (ticks - 1)
        y = int(frac * (height - 1))
        mm = min_mm + frac * (max_mm - min_mm)
        cv2.line(bar, (18, y), (24, y), (255, 255, 255), 1)
        ty = min(max(y + 5, 12), height - 4)
        cv2.putText(bar, "{:.1f}m".format(mm / 1000.0), (26, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return bar


def depth_to_points(depth_mm, bgr, K, min_mm, max_mm, stride=1):
    """Back-project an aligned depth map into camera-frame points (metres).

    Coordinates follow the OpenCV camera convention: X right, Y down, Z forward.
    Returns (points Nx3 float64, colors Nx3 float64 in 0..1 RGB).
    """
    d = depth_mm[::stride, ::stride].astype(np.float32)
    h, w = d.shape
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    u = np.arange(w, dtype=np.float32) * stride
    v = np.arange(h, dtype=np.float32) * stride
    uu, vv = np.meshgrid(u, v)
    valid = (d >= min_mm) & (d <= max_mm)
    z = d[valid] / 1000.0
    x = (uu[valid] - cx) * z / fx
    y = (vv[valid] - cy) * z / fy
    pts = np.stack([x, y, z], axis=1).astype(np.float64)
    if bgr is not None and bgr.shape[:2] == depth_mm.shape[:2]:
        rgb = bgr[::stride, ::stride][valid][:, ::-1].astype(np.float64) / 255.0
    else:
        rgb = np.full_like(pts, 0.7)
    return pts, rgb


def pixel_to_xyz(u, v, z_mm, K):
    """Single pixel + depth (mm) -> (X, Y, Z) in mm, camera frame."""
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    return ((u - cx) * z_mm / fx, (v - cy) * z_mm / fy, float(z_mm))


def frame_intrinsics(frame, calib, socket_name, width, height):
    """Intrinsics for a frame: prefer the frame's own transformation (exact for
    crops/aligned outputs), fall back to calibration scaled to width x height."""
    tr = _safe(frame.getTransformation)
    K = _safe(lambda: tr.getIntrinsicMatrix()) if tr is not None else None
    if K is not None and K[0][0] > 0:
        return [list(map(float, row)) for row in K]
    return calib.getCameraIntrinsics(_socket(socket_name), width, height)


class StatsPoller(threading.Thread):
    """Polls system_stats() in the background.

    Each device stat is a USB RPC round-trip (~20 ms); doing ~10 of them in the
    frame loop stalls it for a large part of every second, so poll here instead.
    `callback(stats_dict)` (optional) is called from this thread after each poll.
    """

    def __init__(self, device, interval_s=1.0, callback=None):
        super().__init__(daemon=True)
        self.device = device
        self.interval_s = interval_s
        self.callback = callback
        self.latest = None
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            stats = system_stats(self.device)
            stats["host_time"] = datetime.now().isoformat(timespec="milliseconds")
            self.latest = stats
            if self.callback is not None:
                try:
                    self.callback(stats)
                except Exception as e:  # noqa: BLE001 - never kill the poller
                    print("stats callback error: {}".format(e))
            self._stop_evt.wait(max(0.0, self.interval_s - (time.monotonic() - t0)))

    def stop(self):
        self._stop_evt.set()
        if self.is_alive():
            self.join(timeout=3.0)
