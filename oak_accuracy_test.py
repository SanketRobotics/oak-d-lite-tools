"""OAK-D Lite depth accuracy tests (DepthAI v3).

E1  Distance : median depth in a box vs. a tape-measured distance
E2  Width    : 3D distance between two clicked points vs. a known length
E3  Flatness : RANSAC plane fit on a flat wall -> RMS / max deviation, tilt

Each measurement averages FRAMES_PER_MEASUREMENT depth frames, asks for the true
value in the console, judges PASS/FAIL, and saves everything to
accuracy_results/<timestamp>/ (results.csv + color/depth/PLY evidence per measurement).

Run:  python oak_accuracy_test.py            (see --help for options)
"""

import argparse
import csv
import math
import sys
import warnings
from datetime import datetime
from pathlib import Path

import cv2
import depthai as dai
import numpy as np
import open3d as o3d

import oak_utils as U

# ================================ CONFIG ====================================
FPS = 30
DEPTH_SIZE = (640, 360)          # depth aligned to undistorted RGB (same as viewer/recorder)
DISPLAY_SCALE = 2                # live window = 1280x720
FRAMES_PER_MEASUREMENT = 30      # frames averaged per measurement (~1 s)
POINT_WINDOW = 7                 # px window (median) around each clicked point (E2)
MIN_VALID_FRAC = 0.5             # a pixel must have depth in >=50% of frames to count
MIN_POINTS = 300                 # minimum valid pixels in the box for E1/E3
RANSAC_DIST_MM = 10.0            # plane-fit inlier threshold (minimum; grows with distance)
MIN_PLANE_INLIER_PCT = 90.0      # E3 fails if fewer points lie on the plane (box not on one flat surface)
OUTPUT_ROOT = Path("accuracy_results")

STEREO = {
    "preset": "DEFAULT",
    "median_filter": "KERNEL_7x7",
    "lr_check": True,
    "subpixel": True,            # needed for accuracy: 8x finer disparity steps
    "extended_disparity": False,
    "confidence_threshold": None,  # None = keep the preset value (~15). In DepthAI v3 a HIGHER
                                   # value is STRICTER (v2 was the opposite): 200 drops ~95% of depth
    "min_depth_mm": 200,
    "max_depth_mm": 10000,
}


# Pass criteria
def depth_tol_pct(z_mm):
    """E1: allowed |error| in % of distance (OAK-D Lite spec-like, with subpixel)."""
    return 2.0 if z_mm <= 3000 else 4.0 if z_mm <= 5000 else 6.0


def width_tol_mm(true_mm, z_mm):
    """E2: 10 mm per metre of distance, or 2 % of the length, whichever is larger."""
    return max(10.0 * z_mm / 1000.0, 0.02 * true_mm)


def plane_tol_mm(z_mm, step_mm):
    """E3: RMS <= 1 % of distance or one disparity step, whichever is larger."""
    return max(0.01 * z_mm, step_mm)
# ============================================================================

HELP = """
Setup
  * Target: flat, matte, TEXTURED surface (poster, newspaper, carpet, printed pattern).
    Plain white walls give no stereo depth.
  * E1/E3: camera facing the surface squarely (the tool reports the tilt).
  * Measure the true distance from the FRONT GLASS of the camera to the surface,
    perpendicular to it. With E1 at 3+ distances the summary fits measured-vs-true,
    so any constant offset of that reference point shows up separately from scale error.
  * Even lighting, camera warmed up a couple of minutes, nothing moving.

Live window controls
  drag left mouse   set the measurement box (E1, E3)
  click             set point A, then point B (E2) - click on MARKS on a flat surface,
                    not on object edges (edges mix foreground/background depth)
  m   E1  measure distance in the box
  w   E2  measure distance A-B
  p   E3  plane fit in the box
  v   cycle view: color / depth / blend
  c   clear points      r   reset box to center
  q   quit and print the summary
After m/w/p, switch to this console to type the true value (Enter = skip).
"""


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def build_pipeline(device):
    p = dai.Pipeline(device)
    rgb = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    left = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    right = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    align_out = rgb.requestOutput(DEPTH_SIZE, dai.ImgFrame.Type.BGR888i, fps=FPS,
                                  enableUndistortion=True)
    stereo = p.create(dai.node.StereoDepth)
    U.configure_stereo(stereo, STEREO)
    left.requestOutput((640, 480), dai.ImgFrame.Type.GRAY8, fps=FPS).link(stereo.left)
    right.requestOutput((640, 480), dai.ImgFrame.Type.GRAY8, fps=FPS).link(stereo.right)
    align_out.link(stereo.inputAlignTo)
    return (p, stereo, stereo.depth.createOutputQueue(maxSize=4, blocking=False),
            align_out.createOutputQueue(maxSize=4, blocking=False))


# ----------------------------------------------------------------------------
# Math
# ----------------------------------------------------------------------------
def temporal_median(stack):
    """Per-pixel median over frames, ignoring zeros; NaN where depth is unreliable."""
    s = stack.astype(np.float32)
    s[s == 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        med = np.nanmedian(s, axis=0)
    med[(stack > 0).mean(axis=0) < MIN_VALID_FRAC] = np.nan
    return med


def roi_points(depth_mm, roi, K):
    """Valid pixels of a (H,W) depth image inside roi -> Nx3 points in mm."""
    x0, y0, x1, y1 = roi
    d = depth_mm[y0:y1, x0:x1].astype(np.float64)
    v, u = np.nonzero(np.isfinite(d) & (d > 0))
    z = d[v, u]
    u = u + x0
    v = v + y0
    return np.stack([(u - K[0][2]) * z / K[0][0], (v - K[1][2]) * z / K[1][1], z], axis=1)


def fit_plane(pts, thresh_mm=RANSAC_DIST_MM):
    """RANSAC plane (mm). Returns dict with residual stats, tilt, inlier ratio.
    rms_mm is over ALL points (inlier-only RMS is capped by the threshold and meaningless)."""
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    (a, b, c, d), inl = pcd.segment_plane(thresh_mm, 3, 2000)
    n = np.array([a, b, c])
    norm = np.linalg.norm(n)
    n, d = n / norm, d / norm
    res = pts @ n + d                       # signed distance of every point (mm)
    inl_res = res[inl]
    return {
        "rms_mm": float(np.sqrt(np.mean(res ** 2))),
        "rms_inliers_mm": float(np.sqrt(np.mean(inl_res ** 2))),
        "p99_abs_mm": float(np.percentile(np.abs(res), 99)),
        "inlier_pct": 100.0 * len(inl) / len(pts),
        "tilt_deg": math.degrees(math.acos(min(1.0, abs(n[2])))),
        "plane_dist_mm": abs(d / n[2]) if abs(n[2]) > 1e-6 else float("nan"),
        "residuals": res,
    }


def disparity_step_mm(z_mm, fx, baseline_mm, subpixel):
    """Depth change for one (sub)pixel of disparity at distance z: z^2 / (f*B)."""
    return z_mm ** 2 / (fx * baseline_mm) / (8.0 if subpixel else 1.0)


def patch_depth(depth_med, u, v, half=POINT_WINDOW // 2):
    p = depth_med[max(0, v - half):v + half + 1, max(0, u - half):u + half + 1]
    p = p[np.isfinite(p)]
    return float(np.median(p)) if p.size else None


# ----------------------------------------------------------------------------
# Session
# ----------------------------------------------------------------------------
class Session:
    FIELDS = ("id", "test", "time", "true_mm", "measured_mm", "error_mm", "error_pct",
              "tolerance", "result", "distance_mm", "temporal_std_mm", "spatial_std_mm",
              "fill_pct", "points", "tilt_deg", "plane_rms_mm", "plane_rms_1frame_mm",
              "plane_p99_mm", "inlier_pct", "disparity_step_mm", "notes")

    def __init__(self, out_dir):
        self.dir = out_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rows = []
        self.f = (self.dir / "results.csv").open("w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS)
        self.w.writeheader()

    def add(self, row):
        row["id"] = len(self.rows) + 1
        row["time"] = datetime.now().isoformat(timespec="seconds")
        out = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
               if k in self.FIELDS}
        self.rows.append(out)
        self.w.writerow(out)
        self.f.flush()
        return row["id"]

    def close(self):
        self.f.close()


def ask_true(prompt):
    try:
        s = input("  >> {} (Enter = skip): ".format(prompt)).strip()
    except EOFError:
        return None
    try:
        return float(s) if s else None
    except ValueError:
        print("  not a number, skipped")
        return None


def judge(err_abs, tol):
    return "PASS" if err_abs <= tol else "FAIL"


def save_evidence(sess, mid, color, depth_med, pts=None, residuals=None):
    if color is not None:
        cv2.imwrite(str(sess.dir / "m{:02d}_color.png".format(mid)), color)
    d16 = np.nan_to_num(depth_med, nan=0).astype(np.uint16)
    cv2.imwrite(str(sess.dir / "m{:02d}_depth_median16.png".format(mid)), d16)
    if pts is not None and len(pts):
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts / 1000.0))
        if residuals is not None:   # color by deviation: blue -20 mm .. red +20 mm
            t = np.clip((residuals + 20.0) / 40.0, 0, 1)
            pcd.colors = o3d.utility.Vector3dVector(np.stack([t, 1 - np.abs(2 * t - 1), 1 - t], 1))
        o3d.io.write_point_cloud(str(sess.dir / "m{:02d}_points.ply".format(mid)), pcd)


# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------
def test_e1(sess, stack, color, roi, K, ctx):
    med = temporal_median(stack)
    pts = roi_points(med, roi, K)
    x0, y0, x1, y1 = roi
    fill = 100.0 * (stack[:, y0:y1, x0:x1] > 0).mean()
    if len(pts) < MIN_POINTS:
        print("  E1: only {} valid pixels in the box (fill {:.0f}%) - need a textured target"
              .format(len(pts), fill))
        return
    per_frame = []
    for f in stack:
        r = f[y0:y1, x0:x1]
        r = r[r > 0]
        if r.size:
            per_frame.append(float(np.median(r)))
    z = float(np.median(pts[:, 2]))
    plane = fit_plane(pts)
    step = disparity_step_mm(z, ctx["fx"], ctx["baseline_mm"], STEREO["subpixel"])
    print("  E1 measured {:.1f} mm  (temporal std {:.1f} mm, spatial std {:.1f} mm, fill {:.0f}%, "
          "tilt {:.1f} deg, 1 disparity step = {:.1f} mm)".format(
              z, np.std(per_frame), np.std(pts[:, 2]), fill, plane["tilt_deg"], step))
    if plane["tilt_deg"] > 5:
        print("  !! surface is tilted {:.1f} deg - box median is then not the perpendicular "
              "distance; face the target squarely".format(plane["tilt_deg"]))
    true = ask_true("true distance in mm")
    row = {"test": "E1 distance", "measured_mm": z, "distance_mm": z,
           "temporal_std_mm": float(np.std(per_frame)), "spatial_std_mm": float(np.std(pts[:, 2])),
           "fill_pct": fill, "points": len(pts), "tilt_deg": plane["tilt_deg"],
           "disparity_step_mm": step}
    if true:
        err = z - true
        tol = depth_tol_pct(true)
        row.update(true_mm=true, error_mm=err, error_pct=100 * err / true,
                   tolerance="{:.0f}%".format(tol), result=judge(abs(100 * err / true), tol))
        print("  E1 error {:+.1f} mm ({:+.2f}%)  tolerance {:.0f}%  -> {}".format(
            err, 100 * err / true, tol, row["result"]))
    mid = sess.add(row)
    save_evidence(sess, mid, color, med, pts)


def test_e2(sess, stack, color, A, B, K, ctx):
    med = temporal_median(stack)
    xyz = []
    for name, (u, v) in (("A", A), ("B", B)):
        z = patch_depth(med, u, v)
        if z is None:
            print("  E2: no stable depth at point {} ({},{}) - pick a textured spot".format(name, u, v))
            return
        xyz.append(np.array(U.pixel_to_xyz(u, v, z, K)))
    dist = float(np.linalg.norm(xyz[0] - xyz[1]))
    per_frame = []
    for f in stack:
        pf = []
        for (u, v) in (A, B):
            p = f[max(0, v - 3):v + 4, max(0, u - 3):u + 4]
            p = p[p > 0]
            pf.append(np.array(U.pixel_to_xyz(u, v, float(np.median(p)), K)) if p.size else None)
        if pf[0] is not None and pf[1] is not None:
            per_frame.append(float(np.linalg.norm(pf[0] - pf[1])))
    zmean = (xyz[0][2] + xyz[1][2]) / 2
    print("  E2 measured A-B {:.1f} mm  (A z={:.0f} mm, B z={:.0f} mm, temporal std {:.1f} mm)"
          .format(dist, xyz[0][2], xyz[1][2], np.std(per_frame) if per_frame else float("nan")))
    true = ask_true("true A-B length in mm")
    row = {"test": "E2 width", "measured_mm": dist, "distance_mm": zmean,
           "temporal_std_mm": float(np.std(per_frame)) if per_frame else None,
           "notes": "A=({},{}) B=({},{})".format(*A, *B)}
    if true:
        err = dist - true
        tol = width_tol_mm(true, zmean)
        row.update(true_mm=true, error_mm=err, error_pct=100 * err / true,
                   tolerance="{:.1f}mm".format(tol), result=judge(abs(err), tol))
        print("  E2 error {:+.1f} mm ({:+.2f}%)  tolerance {:.1f} mm  -> {}".format(
            err, 100 * err / true, tol, row["result"]))
    mid = sess.add(row)
    save_evidence(sess, mid, color, med)


def test_e3(sess, stack, color, roi, K, ctx):
    med = temporal_median(stack)
    pts = roi_points(med, roi, K)
    pts1 = roi_points(np.where(stack[-1] > 0, stack[-1], np.nan), roi, K)   # single frame
    if len(pts) < MIN_POINTS or len(pts1) < MIN_POINTS:
        print("  E3: not enough depth in the box ({} px) - need a textured flat surface"
              .format(len(pts)))
        return
    z0 = float(np.median(pts[:, 2]))
    step = disparity_step_mm(z0, ctx["fx"], ctx["baseline_mm"], STEREO["subpixel"])
    thresh = max(RANSAC_DIST_MM, 3.0 * step)      # inlier band scales with expected noise
    pl = fit_plane(pts, thresh)
    pl1 = fit_plane(pts1, thresh)
    z = pl["plane_dist_mm"]
    tol = plane_tol_mm(z, step)
    if pl["inlier_pct"] < MIN_PLANE_INLIER_PCT:
        result = "FAIL"
        print("  !! only {:.0f}% of points lie on one plane (need {:.0f}%) - the box is not on a "
              "single flat surface; move it fully onto the wall".format(
                  pl["inlier_pct"], MIN_PLANE_INLIER_PCT))
    else:
        result = judge(pl1["rms_mm"], tol)
    print("  E3 plane at {:.0f} mm (along optical axis), tilt {:.1f} deg, inliers {:.0f}% "
          "(band +-{:.0f} mm)".format(z, pl["tilt_deg"], pl["inlier_pct"], thresh))
    print("     RMS deviation: single frame {:.1f} mm | {}-frame median {:.1f} mm | "
          "99th pct |dev| {:.1f} mm".format(pl1["rms_mm"], len(stack), pl["rms_mm"],
                                            pl["p99_abs_mm"]))
    print("     tolerance {:.1f} mm (single frame)  -> {}".format(tol, result))
    mid = sess.add({"test": "E3 flatness", "measured_mm": pl1["rms_mm"], "distance_mm": z,
                    "tilt_deg": pl["tilt_deg"], "plane_rms_mm": pl["rms_mm"],
                    "plane_rms_1frame_mm": pl1["rms_mm"], "plane_p99_mm": pl["p99_abs_mm"],
                    "inlier_pct": pl["inlier_pct"], "points": len(pts),
                    "disparity_step_mm": step, "tolerance": "{:.1f}mm".format(tol),
                    "result": result})
    save_evidence(sess, mid, color, med, pts, pl["residuals"])


def print_summary(sess):
    rows = sess.rows
    print("\n======================== Accuracy summary ========================")
    if not rows:
        print("no measurements")
        return
    print("{:>2} {:<12} {:>9} {:>10} {:>9} {:>8} {:>9}  {}".format(
        "id", "test", "true mm", "measured", "error", "err %", "tol", "result"))
    for r in rows:
        print("{:>2} {:<12} {:>9} {:>10} {:>9} {:>8} {:>9}  {}".format(
            r["id"], r["test"], U.fmt(r.get("true_mm"), "{:.0f}", "-"),
            U.fmt(r.get("measured_mm"), "{:.1f}", "-"), U.fmt(r.get("error_mm"), "{:+.1f}", "-"),
            U.fmt(r.get("error_pct"), "{:+.2f}", "-"), r.get("tolerance") or "-",
            r.get("result") or "(no true value)"))
    e1 = [(r["true_mm"], r["measured_mm"]) for r in rows
          if r["test"].startswith("E1") and r.get("true_mm")]
    t_vals = [t for t, _ in e1]
    if len(e1) >= 2 and max(t_vals) - min(t_vals) < 200:
        print("\nE1 fit skipped: need true distances at least 200 mm apart "
              "(e.g. 0.5, 1, 2 m) to separate scale error from offset")
    elif len(e1) >= 2:
        t, m = np.array(e1).T
        slope, offset = np.polyfit(t, m, 1)
        print("\nE1 fit: measured = {:.4f} x true {:+.1f} mm".format(slope, offset))
        print("  scale error {:+.2f}% (calibration/baseline), offset {:+.1f} mm "
              "(reference point: Z=0 is inside the camera, not at the front glass)".format(
                  100 * (slope - 1), offset))
    n_pass = sum(r.get("result") == "PASS" for r in rows)
    n_fail = sum(r.get("result") == "FAIL" for r in rows)
    print("\n{} PASS, {} FAIL, {} without a true value".format(n_pass, n_fail,
                                                              len(rows) - n_pass - n_fail))
    print("Results: {}".format((sess.dir / "results.csv").resolve()))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="OAK-D Lite depth accuracy tests E1-E3")
    ap.add_argument("--frames", type=int, default=FRAMES_PER_MEASUREMENT,
                    help="frames averaged per measurement (default %(default)s)")
    ap.add_argument("--preset", default=STEREO["preset"],
                    help="stereo preset (DEFAULT, ROBOTICS, HIGH_DETAIL, DENSITY, ...)")
    ap.add_argument("--no-subpixel", action="store_true", help="test with subpixel off")
    ap.add_argument("--extended", action="store_true", help="extended disparity (close range)")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    STEREO.update(preset=args.preset.upper(), subpixel=not args.no_subpixel,
                  extended_disparity=args.extended)

    try:
        device, _ = U.connect_device()
    except RuntimeError as e:
        print("ERROR: " + str(e), file=sys.stderr)
        return 2
    print(HELP)
    sess = Session(args.output or OUTPUT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    pipeline = None
    try:
        calib = device.readCalibration()
        pipeline, stereo, depth_q, color_q = build_pipeline(device)
        eff = U.stereo_readback(stereo)
        baseline_mm = 10.0 * calib.getBaselineDistance(dai.CameraBoardSocket.CAM_C,
                                                       dai.CameraBoardSocket.CAM_B, False)
        pipeline.start()
        print("Stereo: preset {}  subpixel {}  extended {}  median {}  LR-check {}  "
              "confidence {}  | baseline {:.1f} mm".format(
                  STEREO["preset"], eff["subpixel"], eff["extended_disparity"],
                  eff["median_filter"], eff["lr_check"], eff["confidence_threshold"], baseline_mm))
        if not eff["subpixel"]:
            print("!! subpixel is OFF: depth comes in coarse steps, expect larger errors")
        if eff["subpixel"] and eff["extended_disparity"]:
            print("!! extended + subpixel: the device disables the median filter "
                  "(max disparity > 1024), so depth is noisier")

        W, H = DEPTH_SIZE
        bw, bh = int(W * 0.15), int(H * 0.15)
        default_roi = (W // 2 - bw // 2, H // 2 - bh // 2, W // 2 + bw // 2, H // 2 + bh // 2)
        st = {"roi": default_roi, "A": None, "B": None, "drag": None, "view": 2}
        K = None
        depth = color = None

        def on_mouse(ev, x, y, flags, _):
            u, v = min(x // DISPLAY_SCALE, W - 1), min(y // DISPLAY_SCALE, H - 1)
            if ev == cv2.EVENT_LBUTTONDOWN:
                st["drag"] = (u, v, u, v)
            elif ev == cv2.EVENT_MOUSEMOVE and st["drag"] and flags & cv2.EVENT_FLAG_LBUTTON:
                st["drag"] = st["drag"][:2] + (u, v)
            elif ev == cv2.EVENT_LBUTTONUP and st["drag"]:
                x0, y0, x1, y1 = st["drag"]
                st["drag"] = None
                if abs(x1 - x0) > 4 and abs(y1 - y0) > 4:
                    st["roi"] = tuple(int(v) for v in (min(x0, x1), min(y0, y1),
                                                       max(x0, x1), max(y0, y1)))
                elif st["A"] is None or st["B"] is not None:
                    st["A"], st["B"] = (int(u), int(v)), None
                else:
                    st["B"] = (int(u), int(v))

        win = "OAK accuracy test (m=E1 w=E2 p=E3 v=view q=quit)"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, on_mouse)
        ctx = {"baseline_mm": baseline_mm, "fx": None}

        def collect(n):
            print("  capturing {} frames - keep the camera still...".format(n))
            frames, col = [], None
            while len(frames) < n:
                frames.append(depth_q.get().getFrame().copy())
                c = color_q.tryGet()
                if c is not None:
                    col = c.getCvFrame()
            return np.stack(frames), (col if col is not None else color)

        while True:
            m = depth_q.tryGet()
            if m is not None:
                depth = m.getFrame()
                if K is None:
                    K = U.frame_intrinsics(m, calib, "CAM_A", W, H)
                    ctx["fx"] = K[0][0]
            c = color_q.tryGet()
            if c is not None:
                color = c.getCvFrame()
            if depth is None or color is None:
                cv2.waitKey(1)
                continue

            # ---- live display ----
            dcol = U.colorize_depth(depth, STEREO["min_depth_mm"], STEREO["max_depth_mm"])
            view = [color, dcol, cv2.addWeighted(color, 0.5, dcol, 0.5, 0)][st["view"]]
            view = cv2.resize(view, (W * DISPLAY_SCALE, H * DISPLAY_SCALE),
                              interpolation=cv2.INTER_NEAREST)
            s = DISPLAY_SCALE
            x0, y0, x1, y1 = st["roi"]
            cv2.rectangle(view, (x0 * s, y0 * s), (x1 * s, y1 * s), (0, 255, 0), 2)
            if st["drag"]:
                a, b, c2, d2 = st["drag"]
                cv2.rectangle(view, (a * s, b * s), (c2 * s, d2 * s), (0, 255, 255), 1)
            r = depth[y0:y1, x0:x1]
            rv = r[r > 0]
            lines = ["box: median {} mm  fill {:.0f}%  ({}x{} px)".format(
                int(np.median(rv)) if rv.size else "-", 100.0 * rv.size / max(1, r.size),
                x1 - x0, y1 - y0)]
            for name, pt in (("A", st["A"]), ("B", st["B"])):
                if pt:
                    cv2.drawMarker(view, (pt[0] * s, pt[1] * s), (255, 255, 255),
                                   cv2.MARKER_CROSS, 24, 2)
                    cv2.putText(view, name, (pt[0] * s + 8, pt[1] * s - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if st["A"] and st["B"]:
                cv2.line(view, (st["A"][0] * s, st["A"][1] * s),
                         (st["B"][0] * s, st["B"][1] * s), (255, 255, 255), 1)
                za = patch_depth(np.where(depth > 0, depth, np.nan).astype(np.float32), *st["A"])
                zb = patch_depth(np.where(depth > 0, depth, np.nan).astype(np.float32), *st["B"])
                if za and zb:
                    pa = np.array(U.pixel_to_xyz(*st["A"], za, K))
                    pb = np.array(U.pixel_to_xyz(*st["B"], zb, K))
                    lines.append("A-B live: {:.0f} mm".format(np.linalg.norm(pa - pb)))
            lines.append("m: E1 distance   w: E2 A-B   p: E3 plane   v: view   q: quit  "
                         "({} measurements)".format(len(sess.rows)))
            U.put_lines(view, lines, scale=0.6, line_h=24)
            cv2.imshow(win, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("v"):
                st["view"] = (st["view"] + 1) % 3
            elif key == ord("c"):
                st["A"] = st["B"] = None
            elif key == ord("r"):
                st["roi"] = default_roi
            elif key == ord("m"):
                print("\n[E1] distance, box {}".format(st["roi"]))
                stack, col = collect(args.frames)
                test_e1(sess, stack, col, st["roi"], K, ctx)
            elif key == ord("w"):
                if not (st["A"] and st["B"]):
                    print("E2: click two points (A and B) first")
                    continue
                print("\n[E2] A-B length, A={} B={}".format(st["A"], st["B"]))
                stack, col = collect(args.frames)
                test_e2(sess, stack, col, st["A"], st["B"], K, ctx)
            elif key == ord("p"):
                print("\n[E3] plane fit, box {}".format(st["roi"]))
                stack, col = collect(args.frames)
                test_e3(sess, stack, col, st["roi"], K, ctx)
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        cv2.destroyAllWindows()
        if pipeline is not None and pipeline.isRunning():
            pipeline.stop()
        device.close()
        sess.close()
        print_summary(sess)


if __name__ == "__main__":
    sys.exit(main())
