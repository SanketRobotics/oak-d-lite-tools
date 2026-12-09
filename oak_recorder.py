"""OAK-D Lite recorder (DepthAI v3): records every stream plus all parameters.

Output folder (default recordings/YYYY-MM-DD_HH-MM-SS/):
  color.h264 / color.mp4     on-device H.264/H.265 encoded RGB video
  left.h264  / left.mp4      encoded left mono video
  right.h264 / right.mp4     encoded right mono video
  depth/depth_<seq>.png      raw 16-bit depth (mm), aligned to the RGB camera, lossless
  pointcloud/pcl_<seq>.ply   RGB-colored point clouds every N depth frames
  metadata.csv               one row per frame per stream
  system_stats.csv           chip temperature / CPU / memory / USB, every 1 s
  imu.csv                    accel + gyro samples (only if the unit has an IMU)
  calibration.json           full calibration dump
  session_info.json          device, board, sensor modes, stream parameters, settings,
                             timing, frame/drop counts

With preview on, an "Info" window shows live parameters on 5 pages (key p):
Recording status, Overview (device/board/system/IMU), Streams, Cameras & sensor modes,
Calibration. With --no-preview the same start-up parameters are printed to the console.

Examples:
  python oak_recorder.py                         # record until Ctrl+C
  python oak_recorder.py --duration 60 --fps 30 --color-res 4k --no-preview
"""

import argparse
import csv
import json
import signal
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import cv2
import depthai as dai
import numpy as np
import open3d as o3d

import oak_info_panel as P
import oak_utils as U

# ================================ CONFIG ====================================
DEFAULT_FPS = 30
DEFAULT_FPS_4K = 15             # see MAX_FPS_4K
DEFAULT_COLOR_RES = "1080p"
DEFAULT_MONO_RES = "480p"
DEFAULT_PCL_EVERY = 30          # save a point cloud every N depth frames
DEFAULT_CODEC = "h264"          # h264 or h265
DEFAULT_OUTPUT_ROOT = Path("recordings")

DEPTH_SIZE = (640, 360)         # depth is aligned to an undistorted RGB output of this size
STEREO = {
    "preset": "ROBOTICS",
    "median_filter": "KERNEL_7x7",
    "lr_check": True,
    "subpixel": False,
    "extended_disparity": False,
    "confidence_threshold": None,  # None = keep the preset value (~15). In DepthAI v3 a HIGHER
                                   # value is STRICTER (v2 was the opposite): 200 drops ~95% of depth
    "min_depth_mm": 200,
    "max_depth_mm": 10000,
}
PCL_STRIDE = 1                  # pixel stride when building saved point clouds
IMU_RATE_HZ = 100
STATS_INTERVAL_S = 1.0
PREVIEW_HZ = 15                 # preview refresh rate (keeps host CPU low)
INFO_REFRESH_S = 1.0            # Info window refresh (preview mode)
CONVERT_TO_MP4 = True           # remux .h264/.h265 -> .mp4 at the end (needs PyAV, no re-encode)
KEEP_RAW_BITSTREAM = True       # keep the raw .h264/.h265 next to the .mp4
DEPTH_PNG_COMPRESSION = 1       # 0..9 (lossless either way; 1 = fast)
WRITER_THREADS = 2              # background threads writing depth PNG / PLY files
MAX_PENDING_WRITES = 240        # if disk can't keep up, depth frames beyond this are skipped

# Hardware limits (measured on OAK-D-LITE-AF, depthai 3.13):
ENCODER_BUDGET_MPIX_S = 248.8   # all H.264/H.265 encoders combined (= 4K @ 30)
SIPP_BUFFER_4K = 32 * 1024      # 4K: enlarged SIPP buffers so the stereo median filter fits
NO_DATA_TIMEOUT_S = 5.0         # abort if no video arrives for this long (device error)
MAX_FPS_4K = 15                 # 4K + mono encoding: 4K@30 exceeds the encoder budget, and the
                                # IMX214 4K output silently stalls at 20-28 FPS; <=15 works
# ============================================================================

COLOR_RESOLUTIONS = {"720p": (1280, 720), "1080p": (1920, 1080), "4k": (3840, 2160)}
MONO_RESOLUTIONS = {"480p": (640, 480), "400p": (640, 400)}
VIDEO_STREAMS = ("color", "left", "right")

METADATA_FIELDS = (
    "stream", "frame_index", "sequence_number", "device_timestamp_s", "host_timestamp_s",
    "host_receive_time", "exposure_us", "iso", "lens_position", "color_temperature_k",
    "measured_fps", "file",
)
STATS_FIELDS = (
    "host_time", "chip_temp_avg_c", "chip_temp_css_c", "chip_temp_mss_c", "chip_temp_upa_c",
    "chip_temp_dss_c", "leon_css_cpu_pct", "leon_mss_cpu_pct", "ddr_used_bytes",
    "ddr_total_bytes", "cmx_used_bytes", "cmx_total_bytes", "css_heap_used_bytes",
    "css_heap_total_bytes", "mss_heap_used_bytes", "mss_heap_total_bytes", "usb_speed",
)
IMU_FIELDS = ("accel_device_timestamp_s", "accel_x", "accel_y", "accel_z",
              "gyro_device_timestamp_s", "gyro_x", "gyro_y", "gyro_z", "host_receive_time")


def parse_args():
    ap = argparse.ArgumentParser(description="Record all OAK-D Lite streams and parameters.")
    ap.add_argument("--duration", type=float, default=None,
                    help="recording length in seconds (default: until Ctrl+C)")
    ap.add_argument("--fps", type=int, default=None,
                    help="camera FPS (default {}; {} for 4K)".format(DEFAULT_FPS, DEFAULT_FPS_4K))
    ap.add_argument("--color-res", type=str.lower, choices=list(COLOR_RESOLUTIONS),
                    default=DEFAULT_COLOR_RES, help="RGB video resolution (default %(default)s)")
    ap.add_argument("--mono-res", type=str.lower, choices=list(MONO_RESOLUTIONS),
                    default=DEFAULT_MONO_RES, help="mono resolution (default %(default)s)")
    ap.add_argument("--pcl-every", type=int, default=DEFAULT_PCL_EVERY,
                    help="save a point cloud every N depth frames, 0 = never (default %(default)s)")
    ap.add_argument("--codec", type=str.lower, choices=("h264", "h265"), default=DEFAULT_CODEC,
                    help="on-device video codec (default %(default)s)")
    ap.add_argument("--no-preview", action="store_true", help="record without preview windows")
    ap.add_argument("--output", type=Path, default=None,
                    help="output folder (default recordings/<timestamp>)")
    a = ap.parse_args()
    if a.fps is None:
        a.fps = DEFAULT_FPS_4K if a.color_res == "4k" else DEFAULT_FPS
    if not 1 <= a.fps <= 60:
        ap.error("--fps must be between 1 and 60")
    if a.pcl_every < 0:
        ap.error("--pcl-every must be >= 0")
    if a.duration is not None and a.duration <= 0:
        ap.error("--duration must be > 0")
    if a.color_res == "4k" and a.fps > MAX_FPS_4K:
        ap.error("4K recording works up to --fps {} on the OAK-D Lite (with both mono streams "
                 "encoded). Use --fps {} or lower, or --color-res 1080p for 30 FPS."
                 .format(MAX_FPS_4K, MAX_FPS_4K))
    cw, ch = COLOR_RESOLUTIONS[a.color_res]
    mw, mh = MONO_RESOLUTIONS[a.mono_res]
    load = (cw * ch + 2 * mw * mh) * a.fps / 1e6
    if load > ENCODER_BUDGET_MPIX_S:
        ap.error("encoder load {:.0f} MPix/s exceeds the hardware limit of {} MPix/s; "
                 "lower --fps or --color-res".format(load, ENCODER_BUDGET_MPIX_S))
    return a


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def build_pipeline(device, args, imu_type):
    color_size = COLOR_RESOLUTIONS[args.color_res]
    mono_size = MONO_RESOLUTIONS[args.mono_res]
    profile = (dai.VideoEncoderProperties.Profile.H264_MAIN if args.codec == "h264"
               else dai.VideoEncoderProperties.Profile.H265_MAIN)
    p = dai.Pipeline(device)
    if args.color_res == "4k":
        # The 4K ISP pipeline leaves too little SIPP memory for the stereo median filter
        # ("'Median' out of system resources" -> device halts). Measured fix: 32 KB buffers.
        p.setSippBufferSize(SIPP_BUFFER_4K)
        p.setSippDmaBufferSize(SIPP_BUFFER_4K)

    rgb = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    left = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    right = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)

    # NV12 everywhere: the video encoder needs NV12, and StereoDepth reads the luma
    # plane of NV12 directly. Sharing one NV12 output per mono camera between the
    # encoder and stereo measured a steady 30 FPS on all streams; GRAY8 is rejected
    # by the encoder, and YUV400p or separate outputs cost device throughput (~23-28 FPS).
    cam_outs = {
        "color": rgb.requestOutput(color_size, dai.ImgFrame.Type.NV12, fps=args.fps),
        "left": left.requestOutput(mono_size, dai.ImgFrame.Type.NV12, fps=args.fps),
        "right": right.requestOutput(mono_size, dai.ImgFrame.Type.NV12, fps=args.fps),
    }
    # Small undistorted RGB used for depth alignment + point-cloud colors + preview.
    aligned_out = rgb.requestOutput(DEPTH_SIZE, dai.ImgFrame.Type.BGR888i, fps=args.fps,
                                    enableUndistortion=True)

    enc_queues, encoders = {}, {}
    for name, out in cam_outs.items():
        enc = p.create(dai.node.VideoEncoder)
        enc.setDefaultProfilePreset(args.fps, profile)
        out.link(enc.input)
        encoders[name] = enc
        # Blocking: never silently drop encoded packets (that would corrupt the video).
        enc_queues[name] = enc.bitstream.createOutputQueue(maxSize=60, blocking=True)

    stereo = p.create(dai.node.StereoDepth)
    U.configure_stereo(stereo, STEREO)
    cam_outs["left"].link(stereo.left)
    cam_outs["right"].link(stereo.right)
    aligned_out.link(stereo.inputAlignTo)

    depth_q = stereo.depth.createOutputQueue(maxSize=30, blocking=False)
    aligned_q = aligned_out.createOutputQueue(maxSize=8, blocking=False)

    imu_q = None
    if imu_type:
        imu = p.create(dai.node.IMU)
        imu.enableIMUSensor([dai.IMUSensor.ACCELEROMETER_RAW, dai.IMUSensor.GYROSCOPE_RAW],
                            IMU_RATE_HZ)
        imu.setBatchReportThreshold(5)
        imu.setMaxBatchReports(20)
        imu_q = imu.out.createOutputQueue(maxSize=100, blocking=False)

    encoder_settings = {
        name: {
            "codec": args.codec,
            "profile": str(profile).split(".")[-1],
            "bitrate_kbps": U._safe(enc.getBitrateKbps),
            "keyframe_frequency": U._safe(enc.getKeyframeFrequency),
            "num_b_frames": U._safe(enc.getNumBFrames),
            "frame_rate": U._safe(enc.getFrameRate),
        } for name, enc in encoders.items()
    }
    return p, stereo, enc_queues, depth_q, aligned_q, imu_q, encoder_settings


# ----------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------
def remux_to_mp4(src, dst, codec, timestamps_s, fps):
    """Losslessly wrap an elementary H.264/H.265 stream into MP4 using real device
    timestamps (no re-encoding). Returns a status string."""
    try:
        import av
    except ImportError:
        return "skipped: PyAV not installed (pip install av)"
    tb = Fraction(1, 90000)
    n = 0
    with av.open(str(src), format="h264" if codec == "h264" else "hevc") as inp, \
            av.open(str(dst), "w", format="mp4") as out:
        istream = inp.streams.video[0]
        ostream = out.add_stream_from_template(istream, opaque=True)  # copy, no encoder
        if codec == "h265":
            ostream.codec_tag = "hvc1"  # better player compatibility
        t0 = timestamps_s[0] if timestamps_s else 0.0
        last_pts = -1
        for pkt in inp.demux(istream):
            if pkt.size == 0:
                continue
            t = (timestamps_s[n] - t0) if n < len(timestamps_s) else n / float(fps)
            pts = max(int(round(t / tb)), last_pts + 1)
            pkt.pts = pkt.dts = pts
            pkt.duration = int(round(1.0 / fps / tb))  # nominal; demuxer's is in its own time base
            pkt.time_base = tb
            pkt.stream = ostream
            out.mux(pkt)
            last_pts = pts
            n += 1
    note = "" if n == len(timestamps_s) else \
        " (packet count {} != {} timestamps; extra frames use nominal FPS)".format(
            n, len(timestamps_s))
    return "ok: {} frames{}".format(n, note)


def write_png(path, depth):
    cv2.imwrite(str(path), depth, [cv2.IMWRITE_PNG_COMPRESSION, DEPTH_PNG_COMPRESSION])


def write_ply(path, depth, color, K):
    pts, cols = U.depth_to_points(depth, color, K, STEREO["min_depth_mm"],
                                  STEREO["max_depth_mm"], PCL_STRIDE)
    if not len(pts):
        return
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)
    o3d.io.write_point_cloud(str(path), pcd, write_ascii=False)


def folder_size(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


# ----------------------------------------------------------------------------
# Recording
# ----------------------------------------------------------------------------
def record(args):
    stop = threading.Event()

    def on_signal(signum, _frame):
        if not stop.is_set():
            print("\nStop requested (signal {}), finishing files...".format(signum))
        stop.set()

    signal.signal(signal.SIGINT, on_signal)
    if hasattr(signal, "SIGBREAK"):  # Windows Ctrl+Break / console close
        signal.signal(signal.SIGBREAK, on_signal)

    device, imu_type = U.connect_device()
    start_wall = datetime.now()
    out_dir = args.output or DEFAULT_OUTPUT_ROOT / start_wall.strftime("%Y-%m-%d_%H-%M-%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "depth").mkdir(exist_ok=True)
    if args.pcl_every:
        (out_dir / "pointcloud").mkdir(exist_ok=True)
    print("Output folder: {}".format(out_dir.resolve()))

    color_size = COLOR_RESOLUTIONS[args.color_res]
    mono_size = MONO_RESOLUTIONS[args.mono_res]
    ext = "h264" if args.codec == "h264" else "h265"
    info = U.device_info(device, imu_type)
    calib = device.readCalibration()
    calib_summary = U.calibration_dict(calib)
    board = U.board_info(device, calib)      # static parameters: read once, before streaming
    cams = U.camera_features(device)
    pairs = U.stereo_pairs(device)
    print("\n".join(P.startup_summary(info, board, cams, pairs)))

    # ---- calibration.json (written immediately, so it exists even after a crash) ----
    calib_doc = {
        "eeprom_full_dump": calib.eepromToJson(),
        "summary": calib_summary,
        "recorded_stream_intrinsics": {
            "color_{}x{}".format(*color_size): calib.getCameraIntrinsics(
                dai.CameraBoardSocket.CAM_A, *color_size),
            "left_{}x{}".format(*mono_size): calib.getCameraIntrinsics(
                dai.CameraBoardSocket.CAM_B, *mono_size),
            "right_{}x{}".format(*mono_size): calib.getCameraIntrinsics(
                dai.CameraBoardSocket.CAM_C, *mono_size),
        },
        "units": {"extrinsics_translation": "cm", "baseline": "cm", "depth": "mm"},
    }
    if imu_type:
        calib_doc["imu_extrinsics_from_cam_a"] = U._safe(
            lambda: calib.getCameraToImuExtrinsics(dai.CameraBoardSocket.CAM_A))

    def write_calibration():
        with (out_dir / "calibration.json").open("w", encoding="utf-8") as f:
            json.dump(calib_doc, f, indent=2, default=str)
    write_calibration()

    pipeline = None
    poller = None
    pool = ThreadPoolExecutor(max_workers=WRITER_THREADS)
    pending = {"n": 0}
    pending_lock = threading.Lock()
    files = {}
    stats = {name: U.SeqTracker(args.fps) for name in VIDEO_STREAMS + ("depth",)}
    fpsc = {name: U.FpsCounter() for name in stats}
    video_ts = {name: [] for name in VIDEO_STREAMS}
    counters = {"depth_skipped_disk": 0, "pointclouds": 0, "imu_samples": 0, "write_errors": 0}
    first_frame_t = None
    end_t = None
    failure = None              # set if the device stops delivering data
    depth_K = None
    stereo_eff = None
    enc_settings = None
    last_msg = {}               # latest frame per stream (for the Info window)
    first_params = {}           # frame parameters of the first frame of each stream
    imu_state = {"latest": None, "count_at_refresh": 0}
    try:
        pipeline, stereo, enc_qs, depth_q, aligned_q, imu_q, enc_settings = build_pipeline(
            device, args, imu_type)
        stereo_eff = U.stereo_readback(stereo)

        # ---- open output files ----
        for name in VIDEO_STREAMS:
            files[name] = (out_dir / "{}.{}".format(name, ext)).open("wb")
        files["meta"] = (out_dir / "metadata.csv").open("w", newline="", encoding="utf-8")
        meta_w = csv.DictWriter(files["meta"], fieldnames=METADATA_FIELDS)
        meta_w.writeheader()
        files["stats"] = (out_dir / "system_stats.csv").open("w", newline="", encoding="utf-8")
        stats_w = csv.DictWriter(files["stats"], fieldnames=STATS_FIELDS, extrasaction="ignore")
        stats_w.writeheader()
        stats_lock = threading.Lock()
        imu_w = None
        if imu_type:
            files["imu"] = (out_dir / "imu.csv").open("w", newline="", encoding="utf-8")
            imu_w = csv.writer(files["imu"])
            imu_w.writerow(IMU_FIELDS)

        def on_stats(s):
            with stats_lock:
                if not files["stats"].closed:
                    stats_w.writerow(s)
                    files["stats"].flush()

        def submit(fn, *a):
            def run():
                try:
                    fn(*a)
                except Exception as e:  # noqa: BLE001
                    counters["write_errors"] += 1
                    print("write error: {}".format(e))
                finally:
                    with pending_lock:
                        pending["n"] -= 1
            with pending_lock:
                if pending["n"] >= MAX_PENDING_WRITES:
                    return False
                pending["n"] += 1
            pool.submit(run)
            return True

        pipeline.start()
        poller = U.StatsPoller(device, STATS_INTERVAL_S, on_stats)
        poller.start()
        print("Recording {} {}x{} + mono {}x{} @ {} fps, {}. Press Ctrl+C{} to stop.".format(
            args.codec.upper(), color_size[0], color_size[1], mono_size[0], mono_size[1],
            args.fps, "until stopped" if args.duration is None else
            "for {:.0f} s".format(args.duration), "" if args.no_preview else " or q"))

        recent_color = deque(maxlen=10)    # (device_ts, BGR) aligned RGB frames
        fpsc_aligned = U.FpsCounter()
        last_preview = 0.0
        last_info = 0.0
        info_page = 0
        pages = None
        last_status = time.monotonic()
        last_depth_img = None
        preview_ok = not args.no_preview
        pipeline_start_t = time.monotonic()
        last_video_t = None

        # ------------------------------ main loop ------------------------------
        while not stop.is_set():
            now = time.monotonic()
            if first_frame_t is not None and args.duration is not None \
                    and now - first_frame_t >= args.duration:
                break
            busy = False
            recv_time = datetime.now().isoformat(timespec="milliseconds")

            # Encoded video packets (metadata of the source frame travels with them).
            for name, q in enc_qs.items():
                for pkt in q.tryGetAll():
                    busy = True
                    files[name].write(pkt.getData().tobytes())
                    md = U.frame_metadata(pkt)
                    last_msg[name] = pkt
                    if name not in first_params:
                        first_params[name] = stream_params(name, pkt, args, enc_settings)
                    stats[name].add(md["seq"], md["device_ts_s"])
                    fpsc[name].add(md["device_ts_s"])
                    video_ts[name].append(md["device_ts_s"] or 0.0)
                    meta_w.writerow(meta_row(name, stats[name].count - 1, md, fpsc[name].fps,
                                             recv_time, ""))
                    last_video_t = time.monotonic()
                    if first_frame_t is None:
                        first_frame_t = last_video_t

            for m in aligned_q.tryGetAll():
                recent_color.append((U.frame_metadata(m)["device_ts_s"], m.getCvFrame()))
                last_msg["aligned"] = m
                fpsc_aligned.add(U.frame_metadata(m)["device_ts_s"])
                if "aligned" not in first_params:
                    first_params["aligned"] = U.frame_params(m)

            for m in depth_q.tryGetAll():
                busy = True
                md = U.frame_metadata(m)
                last_msg["depth"] = m
                if "depth" not in first_params:
                    first_params["depth"] = U.frame_params(m)
                depth = m.getFrame()
                if depth_K is None:
                    depth_K = U.frame_intrinsics(m, calib, "CAM_A", *DEPTH_SIZE)
                stats["depth"].add(md["seq"], md["device_ts_s"])
                fpsc["depth"].add(md["device_ts_s"])
                fname = "depth/depth_{:08d}.png".format(md["seq"])
                if submit(write_png, out_dir / fname, depth):
                    last_depth_img = depth
                else:
                    counters["depth_skipped_disk"] += 1
                    fname = ""
                n = stats["depth"].count
                if args.pcl_every and fname and (n - 1) % args.pcl_every == 0:
                    color = nearest_color(recent_color, md["device_ts_s"])
                    pname = "pointcloud/pcl_{:08d}.ply".format(md["seq"])
                    if submit(write_ply, out_dir / pname, depth, color, depth_K):
                        counters["pointclouds"] += 1
                        fname += ";" + pname
                meta_w.writerow(meta_row("depth", n - 1, md, fpsc["depth"].fps, recv_time, fname))

            if imu_q is not None:
                for imu_msg in imu_q.tryGetAll():
                    for pk in imu_msg.packets:
                        a, g = pk.acceleroMeter, pk.gyroscope
                        imu_w.writerow((
                            "{:.6f}".format(a.getTimestampDevice().total_seconds()),
                            a.x, a.y, a.z,
                            "{:.6f}".format(g.getTimestampDevice().total_seconds()),
                            g.x, g.y, g.z, recv_time))
                        counters["imu_samples"] += 1
                        imu_state["latest"] = pk

            # ---- preview (throttled) ----
            if preview_ok and now - last_preview >= 1.0 / PREVIEW_HZ:
                last_preview = now
                if recent_color:
                    rgb = recent_color[-1][1].copy()
                    dep = (U.colorize_depth(last_depth_img, STEREO["min_depth_mm"],
                                            STEREO["max_depth_mm"])
                           if last_depth_img is not None else np.zeros_like(rgb))
                    view = np.hstack([rgb, dep])
                    elapsed = 0.0 if first_frame_t is None else now - first_frame_t
                    cv2.circle(view, (18, 18), 8, (0, 0, 255), -1)
                    U.put_lines(view, [
                        "REC {:6.1f}s  {}".format(elapsed, out_dir.name),
                        "  ".join("{} {:.1f}".format(k, fpsc[k].fps) for k in fpsc),
                        "dropped " + " ".join("{}={}".format(k, stats[k].dropped) for k in stats),
                    ], origin=(32, 22), scale=0.45)
                    cv2.imshow("OAK recorder (q = stop)", view)
                if now - last_info >= INFO_REFRESH_S:
                    dt = now - last_info if last_info else INFO_REFRESH_S
                    last_info = now
                    pages = build_info_pages(
                        args, out_dir, info, board, cams, pairs, calib_summary, stereo_eff,
                        enc_settings, poller.latest, imu_type, imu_state, counters, dt,
                        stats, fpsc, fpsc_aligned, last_msg, last_depth_img, pending,
                        first_frame_t, now)
                    cv2.imshow("Info", P.render(RECORDER_PAGES, info_page, pages[info_page]))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("q pressed, stopping...")
                    break
                if key == ord("p") and pages:
                    info_page = (info_page + 1) % len(RECORDER_PAGES)
                    cv2.imshow("Info", P.render(RECORDER_PAGES, info_page, pages[info_page]))
            elif not busy:
                time.sleep(0.002)

            # ---- watchdog: device crash / stalled pipeline ----
            if not pipeline.isRunning():
                failure = "pipeline stopped unexpectedly (device error, see log above)"
            elif last_video_t is None and now - pipeline_start_t > 3 * NO_DATA_TIMEOUT_S:
                failure = "no video received {:.0f} s after start".format(now - pipeline_start_t)
            elif last_video_t is not None and now - last_video_t > NO_DATA_TIMEOUT_S:
                failure = "no video received for {:.0f} s".format(now - last_video_t)
            if failure:
                print("ERROR: {} - stopping and saving what was recorded.".format(failure),
                      file=sys.stderr)
                break

            if now - last_status >= 5.0:
                last_status = now
                el = 0.0 if first_frame_t is None else now - first_frame_t
                print("  {:6.1f}s  frames {}  pending writes {}".format(
                    el, " ".join("{}={}".format(k, stats[k].count) for k in stats), pending["n"]))
        end_t = time.monotonic()
    except RuntimeError as e:  # XLink / device errors raised by queue reads
        failure = "device communication error: {}".format(e)
        print("ERROR: {} - saving what was recorded.".format(failure), file=sys.stderr)
    finally:
        # ---- clean shutdown: stop producers, then flush & close every file ----
        end_wall = datetime.now()
        if end_t is None:
            end_t = time.monotonic()
        if poller is not None:
            poller.stop()
        if pipeline is not None and pipeline.isRunning():
            pipeline.stop()
        pool.shutdown(wait=True)
        for f in files.values():
            if not f.closed:
                f.flush()
                f.close()
        cv2.destroyAllWindows()
        device.close()

    # ---- MP4 conversion (raw bitstreams are complete; wrapping is lossless) ----
    mp4_status = {}
    for name in VIDEO_STREAMS:
        src = out_dir / "{}.{}".format(name, ext)
        if not CONVERT_TO_MP4 or stats[name].count == 0:
            mp4_status[name] = "skipped"
            continue
        try:
            mp4_status[name] = remux_to_mp4(src, out_dir / "{}.mp4".format(name), args.codec,
                                            video_ts[name], args.fps)
            if not KEEP_RAW_BITSTREAM and mp4_status[name].startswith("ok"):
                src.unlink()
        except Exception as e:  # noqa: BLE001 - keep the raw stream if conversion fails
            mp4_status[name] = "failed: {} (raw .{} kept)".format(e, ext)

    duration = 0.0 if first_frame_t is None else end_t - first_frame_t
    if depth_K is not None:
        calib_doc["recorded_stream_intrinsics"]["depth_aligned_{}x{}".format(*DEPTH_SIZE)] = depth_K
        write_calibration()

    session = {
        "device": info,
        "depthai_version": dai.__version__,
        "command_line": sys.argv,
        "start_time": start_wall.isoformat(timespec="milliseconds"),
        "end_time": end_wall.isoformat(timespec="milliseconds"),
        "duration_s": round(duration, 3),
        "settings": {
            "fps": args.fps,
            "color_resolution": args.color_res, "color_size": color_size,
            "mono_resolution": args.mono_res, "mono_size": mono_size,
            "depth_size": DEPTH_SIZE, "depth_aligned_to": "CAM_A (undistorted)",
            "depth_units": "mm", "depth_png_compression": DEPTH_PNG_COMPRESSION,
            "pointcloud_every_n_depth_frames": args.pcl_every, "pointcloud_stride": PCL_STRIDE,
            "stereo_requested": STEREO, "stereo_effective": stereo_eff,
            "encoders": enc_settings,
            "imu": {"type": imu_type or None,
                    "rate_hz": IMU_RATE_HZ if imu_type else None},
            "stats_interval_s": STATS_INTERVAL_S,
            "preview": not args.no_preview,
        },
        "frames_per_stream": {k: v.count for k, v in stats.items()},
        "average_fps_per_stream": {k: round(v.avg_fps, 3) for k, v in stats.items()},
        "dropped_frames_per_stream": {k: v.dropped for k, v in stats.items()},
        "sequence_gaps_per_stream": {k: v.seq_gaps for k, v in stats.items()},
        "dropped_frames_note": "dropped = frames missing vs. the requested FPS (device-timestamp "
                               "gaps). sequence_gaps = skipped sensor sequence numbers; larger "
                               "than dropped when the sensor runs faster than requested "
                               "(IMX214 in 4K mode runs ~30 FPS and frames are decimated).",
        "status": "error: " + failure if failure else "ok",
        "depth_frames_skipped_disk_backlog": counters["depth_skipped_disk"],
        "pointclouds_saved": counters["pointclouds"],
        "imu_samples": counters["imu_samples"],
        "file_write_errors": counters["write_errors"],
        "mp4_conversion": mp4_status,
        "board": board,
        "cameras": cams,
        "stereo_pairs": pairs,
        "stream_parameters_first_frame": first_params,
        "stream_parameters_last_frame": {
            k: U._safe(lambda k=k, m=m: stream_params(k, m, args, enc_settings))
            for k, m in last_msg.items()},
    }
    with (out_dir / "session_info.json").open("w", encoding="utf-8") as f:
        json.dump(session, f, indent=2, default=str)

    # ---- summary ----
    size = folder_size(out_dir)
    print("\n==================== Recording summary ====================")
    if failure:
        print("STATUS        : ERROR - {}".format(failure))
    print("Duration      : {:.1f} s   (requested {} fps)".format(duration, args.fps))
    print("{:<8} {:>8} {:>9} {:>8} {:>9}".format("stream", "frames", "avg fps", "dropped",
                                                 "seq gaps"))
    for k, v in stats.items():
        print("{:<8} {:>8} {:>9.2f} {:>8} {:>9}".format(k, v.count, v.avg_fps, v.dropped,
                                                       v.seq_gaps))
    if counters["depth_skipped_disk"]:
        print("Depth frames skipped (disk too slow): {}".format(counters["depth_skipped_disk"]))
    print("Point clouds  : {}".format(counters["pointclouds"]))
    if imu_type:
        print("IMU samples   : {}".format(counters["imu_samples"]))
    for k, v in mp4_status.items():
        print("{}.mp4 : {}".format(k, v))
    print("Output folder : {}  ({:.1f} MB)".format(out_dir.resolve(), size / 1e6))
    return 3 if failure else 0


def stream_params(name, m, args, enc_settings):
    """U.frame_params, with picture size and codec filled in for encoded video packets."""
    fp = U.frame_params(m)
    if name in VIDEO_STREAMS and fp.get("encoded"):
        w, h = (COLOR_RESOLUTIONS[args.color_res] if name == "color"
                else MONO_RESOLUTIONS[args.mono_res])
        fp["width"], fp["height"] = w, h
        fp["type"] = "{} bitstream".format(args.codec.upper())
        if enc_settings and name in enc_settings:
            fp["encoded"]["profile"] = enc_settings[name]["profile"]
    return fp


RECORDER_PAGES = ("Recording", "Overview", "Streams", "Cameras & sensor modes", "Calibration")


def build_info_pages(args, out_dir, info, board, cams, pairs, calib_summary, stereo_eff,
                     enc_settings, sys_stats, imu_type, imu_state, counters, dt, stats, fpsc,
                     fpsc_aligned, last_msg, last_depth_img, pending, first_frame_t, now):
    """All Info-window pages for the recorder (refreshed every INFO_REFRESH_S)."""
    imu_rate = (counters["imu_samples"] - imu_state["count_at_refresh"]) / max(dt, 1e-3)
    imu_state["count_at_refresh"] = counters["imu_samples"]
    elapsed = 0.0 if first_frame_t is None else now - first_frame_t
    sizes = {}
    for f in out_dir.iterdir():
        if f.is_file():
            sizes[f.name] = f.stat().st_size
    rec = [
        "== Recording ==",
        "folder {}".format(out_dir.resolve()),
        "elapsed {:.1f} s{}   requested {} fps   color {} {}   mono {}".format(
            elapsed, "" if args.duration is None else " of {:.0f} s".format(args.duration),
            args.fps, args.color_res, args.codec.upper(), args.mono_res),
        "{:<8} {:>8} {:>9} {:>8} {:>9}".format("stream", "frames", "fps now", "dropped",
                                               "seq gaps"),
    ]
    for k, v in stats.items():
        rec.append("{:<8} {:>8} {:>9.1f} {:>8} {:>9}".format(k, v.count, fpsc[k].fps,
                                                           v.dropped, v.seq_gaps))
    rec += [
        "point clouds {}   IMU samples {}   pending disk writes {}   write errors {}".format(
            counters["pointclouds"], counters["imu_samples"], pending["n"],
            counters["write_errors"]),
        "== Files ==",
    ]
    for name in sorted(sizes):
        rec.append("{:<22} {:>9.1f} MB".format(name, sizes[name] / 1e6))
    rec.append("depth/  {} PNGs   pointcloud/  {} PLYs".format(
        stats["depth"].count - counters["depth_skipped_disk"], counters["pointclouds"]))
    rec.append("== Encoders ==")
    for k, e in (enc_settings or {}).items():
        rec.append("{:<6} {} {}  bitrate {}  keyframe every {}  B-frames {}  {} fps".format(
            k, e["codec"].upper(), e["profile"],
            "auto" if not e["bitrate_kbps"] else "{} kbps".format(e["bitrate_kbps"]),
            e["keyframe_frequency"], e["num_b_frames"], e["frame_rate"]))
    fparams = {k: stream_params(k, m, args, enc_settings) for k, m in last_msg.items()}
    fps_all = dict(fpsc)
    fps_all["aligned"] = fpsc_aligned
    depth_fill = (100.0 * float((last_depth_img > 0).mean())
                  if last_depth_img is not None else None)
    return [
        rec,
        P.page_overview(info, board, sys_stats, imu_type, imu_state["latest"], imu_rate,
                        counters["imu_samples"]),
        P.page_streams(fparams, fps_all, stereo_eff, STEREO["preset"], depth_fill),
        P.page_cameras(cams, pairs),
        P.page_calibration(calib_summary),
    ]


def meta_row(stream, index, md, fps, recv_time, file_name):
    return {
        "stream": stream,
        "frame_index": index,
        "sequence_number": md["seq"],
        "device_timestamp_s": U.fmt(md["device_ts_s"], "{:.6f}", ""),
        "host_timestamp_s": U.fmt(md["host_synced_ts_s"], "{:.6f}", ""),
        "host_receive_time": recv_time,
        "exposure_us": U.fmt(md["exposure_us"], none=""),
        "iso": U.fmt(md["iso"], none=""),
        "lens_position": U.fmt(md["lens_position"], none=""),
        "color_temperature_k": U.fmt(md["color_temp_k"], none=""),
        "measured_fps": "{:.2f}".format(fps),
        "file": file_name,
    }


def nearest_color(recent, ts):
    if not recent or ts is None:
        return None
    return min(recent, key=lambda item: abs((item[0] or 0) - ts))[1]


def main():
    args = parse_args()
    try:
        return record(args)
    except U.DeviceNotFoundError as e:
        print("ERROR: " + str(e), file=sys.stderr)
        return 2
    except RuntimeError as e:
        print("ERROR: {}".format(e), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
