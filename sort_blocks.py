#!/usr/bin/env python3
"""
UR5e colour sorting: RealSense camera -> block positions -> UR5e picks and sorts them.
 
    python sort_blocks.py calibrate  one-off: camera-to-robot calibration (skip if you already have a matrix)
    python sort_blocks.py setup      one-off: workspace box, HOME pose, drop positions
    python sort_blocks.py setup --drops  re-teach only the three drop positions
    python sort_blocks.py check      no robot/camera: how good is the calibration, is the taught HOME vertical?
    python sort_blocks.py detect     camera only: live block positions in robot-base coordinates
    python sort_blocks.py gripper    open/close test with your two .urp programs
    python sort_blocks.py run        sort the blocks (asks before every pick)
    python sort_blocks.py run --auto sort without asking (Q in the window aborts)
    python sort_blocks.py run --hover only hover above each block (no gripping) to see where the arm goes
 
On the Mac start it through run_sorting.sh (it handles sudo and the camera start-up problem).
"""
import argparse
import json
import math
import os
import socket
import sys
import time
 
import warnings
 
import cv2
import numpy as np
 
warnings.filterwarnings("ignore", message=".*encountered in matmul")   # spurious on macOS/Accelerate
 
# ============================================================== SETTINGS
ROBOT_IP = "192.168.77.2"
CALIBRATION_FILES = ["hand_eye_calibration.json", "hand_eye_calibration.npy", "hand_eye_calibration.txt"]
                                                # 4x4 camera (colour) frame -> robot base, metres; 'calibrate' writes the .json
OPEN_PROGRAM = "OpenRG2_12.urp"                 # gripper programs saved on the pendant
CLOSE_PROGRAM = "CloseRG2_12.urp"
SETUP_FILE = "robot_setup.json"
ROI_FILE = "workspace_roi.json"
LOCK_FILE = ".robot_active"
 
GRIPPER_SECONDS = 3.0        # a gripper program is stopped after this long (covers programs that loop forever)
BLOCK_SIZE = 0.04            # m, cube edge
TABLE_Z_OVERRIDE = None      # robot-base Z of the table in m; None = measure with the camera
TCP_OFFSET = None            # e.g. [0, 0, 0.17, 0, 0, 0]; None = use the TCP set on the robot
GRIP_YAW_DEG = 0.0           # rotate the gripper about vertical (use 90 if the fingers close the wrong way)
TCP_Z_OFFSET = 0.0           # m, grip this much higher (+) / lower (-) than the block centre
GRIP_X_OFFSET = 0.0          # m, shift every grasp in robot X (+ = toward the camera in your set-up)
GRIP_Y_OFFSET = 0.0          # m, shift every grasp in robot Y (+ = right in the camera image)
MAX_STACK = 4                # drop positions are checked for this many stacked blocks before the arm moves
DROP_REACH_MAX = 0.80        # m, shoulder-to-point distance a drop (and the point above it) may have
MIN_TCP_HEIGHT = 0.010       # m, the TCP never goes lower than this above the table
HOVER_HEIGHT = 0.15          # m above the table when travelling over blocks
PLACE_HOVER = 0.10           # m above the drop position when travelling there
PLACE_STEP = (0.0, 0.0, BLOCK_SIZE + 0.003)   # shift for each further block of a colour (default: stack)
CLEARANCE = 0.07             # m, preferred centre distance to the nearest other block
CLEARANCE_MIN = 0.055        # m, below this (gap under ~1.5 cm) a block is never picked
HOVER_TEST_HEIGHT = 0.06     # m above the grasp height for run --hover
CAL_MARGIN = 0.04            # m, a target this far outside the calibrated area is not trusted
PLACE_ZONE_RADIUS = 0.10     # m, detections this close to a drop position are ignored
REACH_MIN, REACH_MAX = 0.25, 0.80   # m, allowed horizontal distance from the robot base axis
 
SPEED_FAST, ACC_FAST = 0.25, 0.6    # m/s, m/s^2
SPEED_SLOW, ACC_SLOW = 0.06, 0.3    # descending / releasing
JOINT_SPEED, JOINT_ACC = 0.5, 0.8   # rad/s, rad/s^2
 
# OpenCV HSV: hue 0-179, saturation 0-255, value 0-255
COLORS = {
    "red":    [((0, 130, 60), (8, 255, 255)), ((170, 130, 60), (179, 255, 255))],
    "yellow": [((14, 100, 90), (35, 255, 255))],
    "blue":   [((100, 90, 25), (135, 255, 200))],
}
MIN_AREA, MAX_AREA = 250, 8000
EXIT_CAMERA = 75
WIN = "UR5e sorting"
KERNEL = np.ones((5, 5), np.uint8)
CAL_HULL = None          # robot-frame (x, y) outline of the blocks used in 'calibrate'
CAL_PIXEL_HULL = None    # the same outline in the camera image
 
 
# ============================================================== utilities
def die(message, code=1):
    print(message, flush=True)
    sys.stdout.flush()
    os._exit(code)           # skips the RealSense shutdown crash on macOS
 
 
def fix_owner(path):
    uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if uid and gid and hasattr(os, "chown"):
        try:
            os.chown(path, int(uid), int(gid))
        except OSError:
            pass
 
 
def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    fix_owner(path)
 
 
def load_calibration():
    """Returns (T, table_z, tcp). T maps camera (colour) frame -> robot base frame in metres.
    table_z and tcp are only known when the file came from the 'calibrate' command, otherwise None."""
    path = next((f for f in CALIBRATION_FILES if os.path.exists(f)), None)
    if path is None:
        die("No calibration found. Run  ./run_sorting.sh calibrate  or put your 4x4 camera->robot-base "
            "matrix into hand_eye_calibration.npy / .json / .txt")
    table_z, tcp, ext = None, None, os.path.splitext(path)[1].lower()
    if ext == ".npy":
        T = np.load(path)
    elif ext == ".json":
        data = json.load(open(path))
        if isinstance(data, dict):
            if "block_center_z" in data:
                table_z = float(data["block_center_z"]) - BLOCK_SIZE / 2
            tcp = data.get("tcp_offset")
            global CAL_HULL, CAL_PIXEL_HULL
            if len(data.get("points", [])) >= 3 and len(data.get("pixels", [])) >= 3:
                CAL_HULL = cv2.convexHull(np.ascontiguousarray(np.array(data["points"], np.float32)[:, :2]))
                CAL_PIXEL_HULL = cv2.convexHull(np.ascontiguousarray(np.array(data["pixels"], np.float32)))
            data = next((data[k] for k in ("T", "matrix", "T_base_cam", "transform") if k in data),
                        next(iter(data.values())))
        T = np.array(data, float)
    else:
        T = np.array(open(path).read().replace(",", " ").replace("[", " ").replace("]", " ").split(), float)
    T = np.array(T, float).reshape(-1)
    if T.size == 12:
        T = np.append(T, [0, 0, 0, 1])
    if T.size != 16:
        die(f"Calibration must hold a 4x4 matrix, found {T.size} numbers in {path}.")
    T = T.reshape(4, 4)
    R = T[:3, :3]
    if np.linalg.norm(R @ R.T - np.eye(3)) > 0.05 or abs(np.linalg.det(R) - 1) > 0.05:
        die(f"The rotation part of the matrix in {path} is not a proper rotation.")
    if np.linalg.norm(T[:3, 3]) > 5:
        print("Calibration translation looks like millimetres - converting to metres.")
        T[:3, 3] /= 1000.0
    print(f"Calibration loaded from {path}")
    return T, table_z, tcp
 
 
def load_setup():
    if not os.path.exists(SETUP_FILE):
        die(f"'{SETUP_FILE}' not found. Run:  python sort_blocks.py setup")
    s = json.load(open(SETUP_FILE))
    for key in ("home_pose", "home_q", "place"):
        if key not in s:
            die(f"'{SETUP_FILE}' is incomplete. Run setup again.")
    for c in COLORS:
        if c not in s["place"]:
            die(f"No drop position for {c}. Run setup again.")
    return s
 
 
def rotvec_to_R(rv):
    return cv2.Rodrigues(np.array(rv, float).reshape(3, 1))[0]
 
 
def tool_down(rv):
    return float(rotvec_to_R(rv)[:, 2] @ np.array([0, 0, -1.0]))     # 1.0 = pointing straight down
 
 
# UR5e kinematics (standard DH). Used to recover which TCP the taught poses were recorded with.
_DH_A = [0, -0.425, -0.3922, 0, 0, 0]
_DH_D = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]
_DH_ALPHA = [math.pi / 2, 0, 0, math.pi / 2, -math.pi / 2, 0]
 
 
def fk_flange(q):
    T = np.eye(4)
    for th, a, d, al in zip(q, _DH_A, _DH_D, _DH_ALPHA):
        ct, st, ca, sa = math.cos(th), math.sin(th), math.cos(al), math.sin(al)
        T = T @ np.array([[ct, -st * ca, st * sa, a * ct],
                          [st, ct * ca, -ct * sa, a * st],
                          [0, sa, ca, d],
                          [0, 0, 0, 1]])
    return T
 
 
def tcp_offset_from(pose, q):
    """TCP offset (flange -> TCP) that the robot had active when it reported `pose` at joint angles `q`."""
    T_tcp = np.eye(4)
    T_tcp[:3, :3], T_tcp[:3, 3] = rotvec_to_R(pose[3:]), pose[:3]
    off = np.linalg.inv(fk_flange(q)) @ T_tcp
    return [float(v) for v in (*off[:3, 3], *cv2.Rodrigues(off[:3, :3])[0].ravel())]
 
 
def tilt_deg(rv):
    """Angle between the tool's pointing direction and straight down."""
    return math.degrees(math.acos(max(-1.0, min(1.0, tool_down(rv)))))
 
 
def grip_rotvec(home_rv):
    if abs(GRIP_YAW_DEG) < 1e-9:
        return [float(v) for v in home_rv]
    a = math.radians(GRIP_YAW_DEG)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return [float(v) for v in cv2.Rodrigues(Rz @ rotvec_to_R(home_rv))[0].ravel()]
 
 
# ============================================================== vision
def detect(image, roi):
    x0, y0, w, h = roi
    hsv = cv2.cvtColor(image[y0:y0 + h, x0:x0 + w], cv2.COLOR_BGR2HSV)
    found = []
    for name, ranges in COLORS.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for low, high in ranges:
            mask |= cv2.inRange(hsv, np.array(low), np.array(high))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if not MIN_AREA <= area <= MAX_AREA:
                continue
            _, _, bw, bh = cv2.boundingRect(c)
            if max(bw, bh) / max(1, min(bw, bh)) > 2.5:
                continue
            c = c + np.array([x0, y0])
            m = cv2.moments(c)
            found.append({"color": name, "contour": c, "area": area,
                          "pixel": (m["m10"] / m["m00"], m["m01"] / m["m00"])})
    return found
 
 
def to_base(us, vs, zs, K, T):
    fx, fy, cx, cy = K
    x, y = (us - cx) / fx * zs, (vs - cy) / fy * zs
    R, t = T[:3, :3], T[:3, 3]
    return np.stack([R[i, 0] * x + R[i, 1] * y + R[i, 2] * zs + t[i] for i in range(3)])
 
 
def ray_plane(u, v, K, T, plane_z):
    """Where the camera ray through pixel (u, v) meets the horizontal plane z = plane_z (robot base frame)."""
    fx, fy, cx, cy = K
    origin = T[:3, 3]
    direction = (T[:3, :3] * np.array([(u - cx) / fx, (v - cy) / fy, 1.0])).sum(axis=1)
    if abs(direction[2]) < 1e-6:
        return None
    t = (plane_z - origin[2]) / direction[2]
    return origin + t * direction if t > 0 else None
 
 
def estimate_table_z(depth, K, T, roi, known=None):
    if TABLE_Z_OVERRIDE is not None:
        return TABLE_Z_OVERRIDE, 1.0
    if known is not None:                       # measured during 'calibrate'
        return known, 1.0
    x0, y0, w, h = roi
    x1, y1 = min(x0 + w, depth.shape[1]), min(y0 + h, depth.shape[0])
    vs, us = np.mgrid[max(y0, 0):y1:4, max(x0, 0):x1:4]
    z = depth[vs, us]
    ok = (z > 0.2) & (z < 3.0)
    if ok.sum() < 200:
        return None, 0.0
    zb = to_base(us[ok].astype(float), vs[ok].astype(float), z[ok].astype(float), K, T)[2]
    bins = np.arange(-1.0, 2.0, 0.005)
    hist, _ = np.histogram(zb, bins)
    peak = int(np.argmax(np.convolve(hist, np.ones(3), "same")))
    centre = (bins[peak] + bins[peak + 1]) / 2
    near = zb[np.abs(zb - centre) < 0.01]
    return float(np.median(near)), near.size / zb.size
 
 
def reach_ring_pixels(K, T, z, radius):
    """Pixels of the circle `radius` m around the robot base axis at height z, for drawing the reach limit."""
    fx, fy, cx, cy = K
    a = np.linspace(-math.pi, math.pi, 240)
    pts = np.stack([radius * np.cos(a), radius * np.sin(a), np.full_like(a, z)])
    Tcb = np.linalg.inv(T)
    cam = Tcb[:3, :3] @ pts + Tcb[:3, 3:4]
    front = cam[2] > 0.05
    if front.sum() < 2:
        return None
    u, v = fx * cam[0, front] / cam[2, front] + cx, fy * cam[1, front] / cam[2, front] + cy
    ok = (np.abs(u) < 5000) & (np.abs(v) < 5000)
    return np.stack([u[ok], v[ok]], 1).astype(np.int32).reshape(-1, 1, 2)
 
 
def locate(image, depth, K, T, roi, table_z, setup=None, height_check=True):
    """Detect blocks and give each one a position in robot-base coordinates.
 
    A cube is centrally symmetric, so the centroid of its silhouette is the image of its centre.
    The centre sits BLOCK_SIZE/2 above the table, so intersecting the camera ray with that plane
    gives the centre without relying on noisy depth."""
    blocks = []
    zones = [np.array(p[:2]) for p in setup["place"].values()] if setup else []
    locate.ignored = 0
    locate.ring = reach_ring_pixels(K, T, table_z + BLOCK_SIZE / 2, REACH_MIN)
    for b in detect(image, roi):
        p = ray_plane(*b["pixel"], K, T, table_z + BLOCK_SIZE / 2)
        if p is None:
            continue
        if any(np.linalg.norm(p[:2] - z) < PLACE_ZONE_RADIUS for z in zones):
            locate.ignored += 1                                   # already sorted / inside a drop zone
            continue
        b["xyz"], b["note"] = p, ""
        if height_check:         # needs depth to agree with the calibration (not the case for flange-level poses)
            mask = np.zeros(depth.shape, np.uint8)
            cv2.drawContours(mask, [b["contour"]], -1, 255, -1)
            vs, us = np.nonzero(mask)
            vs, us = vs[::3], us[::3]
            z = depth[vs, us]
            ok = (z > 0.2) & (z < 3.0)
            if ok.sum() < 30:
                b["note"] = "no depth"
            else:
                top = np.percentile(to_base(us[ok].astype(float), vs[ok].astype(float),
                                            z[ok].astype(float), K, T)[2], 90) - table_z
                b["top"] = float(top)
                if not -0.02 < top < 0.09:
                    b["note"] = f"height {top * 100:.0f}cm?"
        r = math.hypot(p[0], p[1])
        if not b["note"] and not REACH_MIN <= r <= REACH_MAX:
            b["note"] = f"reach {r:.2f}m"
        if not b["note"] and CAL_HULL is not None:
            d = cv2.pointPolygonTest(CAL_HULL, (float(p[0]), float(p[1])), True)
            if d < -CAL_MARGIN:
                b["note"] = f"outside calibrated area ({-d * 100:.0f}cm)"
        blocks.append(b)
    for b in blocks:
        others = [np.linalg.norm(b["xyz"][:2] - o["xyz"][:2]) for o in blocks if o is not b]
        b["clear"] = min(others) if others else 9.9
        b["tight"] = b["clear"] < CLEARANCE                  # pickable, but only after the roomier ones
        if not b["note"] and b["clear"] < CLEARANCE_MIN:
            b["note"] = f"too close ({b['clear'] * 100:.1f}cm)"
        b["ok"] = b["note"] == ""
    return blocks
 
 
def draw(image, blocks, chosen=None, banner=None):
    out = image.copy()
    if CAL_PIXEL_HULL is not None:
        cv2.polylines(out, [CAL_PIXEL_HULL.astype(np.int32)], True, (255, 255, 0), 1, cv2.LINE_AA)
    ring = getattr(locate, "ring", None)
    if ring is not None and len(ring) > 1:            # blocks inside this orange curve are too close to the robot
        cv2.polylines(out, [ring], False, (0, 140, 255), 2, cv2.LINE_AA)
    if banner is not None or CAL_PIXEL_HULL is not None:
        h = out.shape[0]
        cv2.putText(out, "cyan = calibrated area   orange = too close to robot (inside)", (6, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    for b in blocks:
        u, v = int(b["pixel"][0]), int(b["pixel"][1])
        col = (0, 255, 0) if b["ok"] else (0, 0, 255)
        if b is chosen:
            col = (255, 0, 255)
        cv2.drawContours(out, [b["contour"]], -1, col, 3 if b is chosen else 2)
        x, y, z = b["xyz"]
        cv2.putText(out, f"{b['color']} {x:.3f},{y:.3f}", (u - 40, v - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        if b["note"]:
            cv2.putText(out, b["note"], (u - 40, v + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (0, 0, 255), 1, cv2.LINE_AA)
    if banner:
        cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(out, banner, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out
 
 
class Camera:
    def __init__(self):
        try:
            import pyrealsense2 as rs
            cfg = rs.config()
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            self.pipeline = rs.pipeline()
            profile = self.pipeline.start(cfg)
            self.scale = profile.get_device().first_depth_sensor().get_depth_scale()
            self.align = rs.align(rs.stream.color)
            for _ in range(30):
                self.pipeline.wait_for_frames(10000)
        except RuntimeError as err:
            die(f"Camera did not start: {err}", EXIT_CAMERA)
 
    def grab(self, skip=3):
        for _ in range(skip):
            self.pipeline.wait_for_frames(10000)
        frames = self.align.process(self.pipeline.wait_for_frames(10000))
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        i = color.profile.as_video_stream_profile().get_intrinsics()
        return (np.asanyarray(color.get_data()).copy(),
                np.asanyarray(depth.get_data()).astype(np.float32) * self.scale,
                (i.fx, i.fy, i.ppx, i.ppy))
 
    def close(self):
        try:
            self.pipeline.stop()
        except Exception:
            pass
 
 
def get_roi(image, reselect=False):
    if os.path.exists(ROI_FILE) and not reselect:
        return tuple(json.load(open(ROI_FILE)))
    roi = cv2.selectROI("Drag a box around the blocks' workspace, then ENTER", image, showCrosshair=False)
    cv2.destroyAllWindows()
    if roi[2] == 0 or roi[3] == 0:
        die("No workspace selected.")
    roi = tuple(int(v) for v in roi)
    save_json(ROI_FILE, roi)
    return roi
 
 
# ============================================================== robot
def place_poses(setup, color, n, rv):
    """(point above the drop, drop pose) for the n-th block of a colour (n = 0 for the first)."""
    px, py, pz = setup["place"][color][:3]
    px, py, pz = px + PLACE_STEP[0] * n, py + PLACE_STEP[1] * n, pz + PLACE_STEP[2] * n
    return [px, py, pz + PLACE_HOVER, *rv], [px, py, pz, *rv]
 
 
def shoulder_distance(p):
    """Straight-line distance from the UR5e shoulder joint to a point (rough reach check)."""
    return math.sqrt(p[0] ** 2 + p[1] ** 2 + (p[2] - _DH_D[0]) ** 2)
 
 
def drop_problem(color, n, what, pose):
    x, y, z = pose[:3]
    which = "first block" if n == 0 else f"block no. {n + 1} on the stack"
    hint = ("too far from the robot - choose a spot closer in" if shoulder_distance(pose) > DROP_REACH_MAX
            else "too close to the robot base - choose a spot further out" if math.hypot(x, y) < 0.20
            else "check the pendant's safety planes / tool limits, or choose a more central spot")
    return (f"  {color.upper()} {what} ({which}) at x={x:.3f} y={y:.3f} z={z:.3f} is outside the robot's safety "
            f"limits: {math.hypot(x, y):.2f} m out from the base, {shoulder_distance(pose):.2f} m from the shoulder "
            f"-> {hint}")
 
 
def drop_reach_warning(p):
    """Offline check right after a drop position is taught. Returns a message, or '' if it looks fine."""
    top = [p[0], p[1], p[2] + PLACE_HOVER + PLACE_STEP[2] * (MAX_STACK - 1)]
    if shoulder_distance(top) > DROP_REACH_MAX:
        return (f"this spot is {math.hypot(p[0], p[1]):.2f} m out from the base - the arm cannot reach "
                f"{(PLACE_HOVER + PLACE_STEP[2] * (MAX_STACK - 1)) * 100:.0f} cm above it. Choose a spot closer to the robot.")
    if math.hypot(p[0], p[1]) < 0.20:
        return "this spot is too close to the robot base. Choose a spot further out."
    return ""
 
 
class Dashboard:
    """Minimal UR Dashboard client (port 29999), used to run the gripper .urp programs."""
 
    def __init__(self, ip, port=29999, timeout=10):
        self.sock = socket.create_connection((ip, port), timeout=timeout)
        self._line()                                              # greeting
 
    def _line(self):
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = self.sock.recv(1)
            if not chunk:
                raise ConnectionError("Dashboard connection closed")
            buf += chunk
        return buf.decode(errors="replace").strip()
 
    def cmd(self, text):
        self.sock.sendall((text + "\n").encode())
        return self._line()
 
    def remote(self):
        return self.cmd("is in remote control").strip().lower() == "true"
 
    def run_program(self, name, max_seconds=None):
        """Run a .urp once. It is stopped after max_seconds, so a program that loops forever is harmless."""
        max_seconds = GRIPPER_SECONDS if max_seconds is None else max_seconds
        stem = os.path.splitext(name)[0].lower()
        reply = self.cmd(f"load {name}")
        if not reply.lower().startswith("loading program"):
            raise RuntimeError(f"Could not load '{name}' on the robot: {reply}")
        t0 = time.time()
        while stem not in self.cmd("get loaded program").lower():
            if time.time() - t0 > 10:
                raise RuntimeError(f"'{name}' did not finish loading")
            time.sleep(0.2)
        reply = self.cmd("play")
        if not reply.lower().startswith("starting program"):
            raise RuntimeError(f"Could not start '{name}': {reply} (is the pendant in Remote Control mode?)")
        t0, seen = time.time(), False
        while True:
            running = "true" in self.cmd("running").lower()
            seen = seen or running
            if seen and not running:
                return                                            # the program ended by itself
            if not seen and time.time() - t0 > 2.5:
                return                                            # very short program, already finished
            if time.time() - t0 > max_seconds:
                self.cmd("stop")                                  # loops forever / slower than expected
                time.sleep(0.3)
                return
            time.sleep(0.1)
 
    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass
 
 
class Robot:
    def __init__(self, ip, control=True, tcp=None, check_tcp=True):
        from rtde_receive import RTDEReceiveInterface
        self.ip, self.tcp, self.check_tcp = ip, tcp, check_tcp
        self.recv = RTDEReceiveInterface(ip)
        self.dash = Dashboard(ip)
        self.ctrl = None
        try:
            self.check_ready()
            if control:
                self.dash.cmd("stop")        # a control script left over from an earlier run would block the registers
                time.sleep(0.5)
                self._connect_ctrl()
        except Exception:
            self.close()
            raise
 
    def check_ready(self):
        if self.recv.getRobotMode() != 7:
            raise RuntimeError("Robot is not RUNNING. Power on and release the brakes on the pendant.")
        if self.recv.getSafetyMode() not in (1, 2):
            raise RuntimeError("Robot is in a protective/emergency stop. Clear it on the pendant first.")
        if not self.dash.remote():
            raise RuntimeError("Switch the pendant to Remote Control (top right corner) and try again.")
 
    def _drop_ctrl(self):
        if self.ctrl is not None:
            try:
                self.ctrl.stopScript()
            except Exception:
                pass
            try:
                self.ctrl.disconnect()
            except Exception:
                pass
            self.ctrl = None
 
    def _connect_ctrl(self):
        """Connect the control script and set the TCP the taught poses were recorded with.
        (Loading a .urp program can change the robot's active TCP, so this is done after every gripper action.)"""
        from rtde_control import RTDEControlInterface
        for attempt in (1, 2):
            try:
                self.ctrl = RTDEControlInterface(self.ip)
                break
            except RuntimeError as err:
                if "already in use" not in str(err):
                    raise
                if attempt == 1:
                    print("RTDE registers are busy - stopping any leftover script on the robot and retrying...")
                    self.dash.cmd("stop")
                    time.sleep(3)
                    continue
                raise RuntimeError(
                    "The robot says its RTDE registers are in use. Check, in this order:\n"
                    "  1. No other terminal/program is connected to the robot (another run of this script, a URCap, ...).\n"
                    "  2. Pendant: Installation > Fieldbus - disable EtherNet/IP (and PROFINET / MODBUS if enabled), "
                    "then save the installation.\n"
                    "  3. If it still fails: restart the robot (power off and on), then run again.") from err
        try:
            if self.tcp is None:
                return
            self.ctrl.setTcp([float(v) for v in self.tcp])
            if not self.check_tcp:
                return
            try:
                active = self.ctrl.getTCPOffset()
            except AttributeError:
                return
            if max(abs(a - b) for a, b in zip(active[:3], self.tcp[:3])) > 0.02:
                raise RuntimeError(f"The robot did not accept the TCP {np.round(self.tcp[:3], 3).tolist()} "
                                   f"(it reports {np.round(active[:3], 3).tolist()}). Not moving. "
                                   f"Use --no-tcp-check only if you are sure the TCP is right.")
        except Exception:
            self._drop_ctrl()                       # never leave a control script running on a failure
            raise
 
    def gripper(self, program):
        """Run a .urp gripper program. The RTDE control script must not be running meanwhile."""
        if self.ctrl is not None:
            self._drop_ctrl()
            time.sleep(0.5)
        self.dash.run_program(program)
        time.sleep(0.3)
        self._connect_ctrl()
 
    def q(self):
        return list(self.recv.getActualQ())
 
    def movel(self, pose, slow=False):
        speed, acc = (SPEED_SLOW, ACC_SLOW) if slow else (SPEED_FAST, ACC_FAST)
        if not self.ctrl.moveL([float(v) for v in pose], speed, acc):
            raise RuntimeError("moveL failed (protective stop or unreachable pose)")
 
    def movej(self, q):
        if not self.ctrl.moveJ([float(v) for v in q], JOINT_SPEED, JOINT_ACC):
            raise RuntimeError("moveJ failed")
 
    def validate(self, pose, what):
        pose = [float(v) for v in pose]
        if hasattr(self.ctrl, "isPoseWithinSafetyLimits") and not self.ctrl.isPoseWithinSafetyLimits(pose):
            raise RuntimeError(f"{what} is outside the robot's safety limits")
        if hasattr(self.ctrl, "getInverseKinematicsHasSolution") \
                and not self.ctrl.getInverseKinematicsHasSolution(pose):
            raise RuntimeError(f"{what} cannot be reached")
 
    def check_drops(self, setup):
        """Check every drop position (and the point above it, for up to MAX_STACK stacked blocks) before
        the arm moves, so a bad drop position is reported by colour instead of halfway through a pick."""
        rv = grip_rotvec(setup["home_pose"][3:])
        problems = []
        for color in COLORS:
            for n in range(MAX_STACK):
                p_hover, p_down = place_poses(setup, color, n, rv)
                for pose, what in ((p_down, "drop point"), (p_hover, f"point {PLACE_HOVER * 100:.0f} cm above it")):
                    try:
                        self.validate(pose, what)
                    except RuntimeError:
                        problems.append(drop_problem(color, n, what, pose))
                        break
                else:
                    continue
                break
        if problems:
            raise RuntimeError("Some drop positions cannot be used:\n" + "\n".join(problems) +
                               "\nRe-teach them with:  ./run_sorting.sh setup --drops   (keeps the workspace box and HOME)")
        print(f"Drop positions OK for {', '.join(COLORS)} (checked for stacks of {MAX_STACK}).")
 
    def pick_and_place(self, block, table_z, setup, n_placed):
        x, y, zc = (float(v) for v in block["xyz"])
        x, y = x + GRIP_X_OFFSET, y + GRIP_Y_OFFSET
        rv = grip_rotvec(setup["home_pose"][3:])
        z_grasp = max(zc + TCP_Z_OFFSET, table_z + MIN_TCP_HEIGHT)
        z_hover = table_z + HOVER_HEIGHT
        color = block["color"]
        above, down = [x, y, z_hover, *rv], [x, y, z_grasp, *rv]
        p_hover, p_down = place_poses(setup, color, n_placed, rv)
        for pose, what in ((above, "the point above the block"), (down, "the grasp pose"),
                           (p_hover, f"the point above the {color.upper()} drop position"),
                           (p_down, f"the {color.upper()} drop position")):
            try:
                self.validate(pose, what)             # nothing moves unless the whole cycle is valid
            except RuntimeError as err:
                if "drop" in what:
                    raise RuntimeError(drop_problem(color, n_placed, what, pose) +
                                       "\nRe-teach it with:  ./run_sorting.sh setup --drops") from err
                raise
        self.movel(above)
        self.movel(down, slow=True)
        self.gripper(CLOSE_PROGRAM)
        self.movel(above, slow=True)
        self.movel(p_hover)
        self.movel(p_down, slow=True)
        self.gripper(OPEN_PROGRAM)
        self.movel(p_hover, slow=True)
        self.movej(setup["home_q"])
 
    def hover_over(self, block, setup):
        """Move to just above where the program believes the block is, wait, go home. No gripping."""
        x, y, zc = (float(v) for v in block["xyz"])
        x, y = x + GRIP_X_OFFSET, y + GRIP_Y_OFFSET
        pose = [x, y, zc + HOVER_TEST_HEIGHT, *grip_rotvec(setup["home_pose"][3:])]
        self.validate(pose, "the hover point")
        self.movel(pose)
        input(f"The gripper is {HOVER_TEST_HEIGHT * 100:.0f} cm above where the program thinks the block is "
              f"(x={x:.3f} y={y:.3f}). Look at it from above and from the side - is it over the block? Press Enter to go home...")
        self.movej(setup["home_q"])
 
    def stop(self):
        try:
            self.ctrl.stopL(2.0)
        except Exception:
            pass
 
    def close(self):
        if self.ctrl is not None:
            try:
                self.ctrl.stopScript()
            except Exception:
                pass
        self.dash.close()
 
 
# ============================================================== commands
def solve_extrinsics(pixels, points, K):
    """Camera pose from pixel observations of points whose robot-base coordinates are known (PnP).
    Returns T (camera -> base), pixel errors, and errors in mm on the block-centre plane."""
    fx, fy, cx, cy = K
    cam = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
    obj = np.array(points, np.float64).reshape(-1, 1, 3)
    img = np.array(pixels, np.float64).reshape(-1, 1, 2)
    ok, rvec, tvec = cv2.solvePnP(obj, img, cam, None, flags=getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_ITERATIVE))
    if not ok:
        raise RuntimeError("Calibration could not be solved - are the blocks spread out?")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, cam, None, rvec, tvec)
    T_cb = np.eye(4)
    T_cb[:3, :3], T_cb[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    T = np.linalg.inv(T_cb)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, cam, None)
    px_err = np.linalg.norm(proj.reshape(-1, 2) - img.reshape(-1, 2), axis=1)
    zc = float(np.median(np.array(points)[:, 2]))
    mm_err = []
    for (u, v), p in zip(pixels, points):
        q = ray_plane(u, v, K, T, zc)
        mm_err.append(float(np.linalg.norm(q[:2] - np.array(p)[:2]) * 1000) if q is not None else float("inf"))
    return T, px_err, mm_err, zc
 
 
def cmd_calibrate(args):
    """Camera-to-robot calibration. The camera finds the blocks; you guide the open gripper around each one
    and the robot reports where it is. No checkerboard needed."""
    from rtde_receive import RTDEReceiveInterface
    cam = Camera()
    image, _, K = cam.grab()
    roi = get_roi(image)
    print("\nSpread 8 blocks over the whole workspace (not touching, mixed colours, none stacked).")
    print("Keep the robot arm out of the camera's view.")
    input("Press Enter to photograph them...")
    image, _, K = cam.grab(8)
    cam.close()
    blocks = sorted(detect(image, roi), key=lambda b: (round(b["pixel"][1] / 40), b["pixel"][0]))
    if len(blocks) < 6:
        die(f"Only {len(blocks)} blocks found - need at least 6 (8 is better). Check the lighting and workspace box.")
    view = image.copy()
    for i, b in enumerate(blocks, 1):
        cv2.drawContours(view, [b["contour"]], -1, (0, 255, 0), 2)
        cv2.putText(view, str(i), (int(b["pixel"][0]) - 8, int(b["pixel"][1]) + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite("calibration_blocks.png", view)
    fix_owner("calibration_blocks.png")
    cv2.imshow(WIN, view)
    cv2.waitKey(500)
    print(f"\nFound {len(blocks)} blocks, numbered in calibration_blocks.png (also on screen). Do not move them.")
    print("The pendant needs the gripper fingertip TCP active. Use Free Drive (Local mode).")
    recv = RTDEReceiveInterface(args.ip)
    pixels, points, offsets, tilts = [], [], [], []
    for i, b in enumerate(blocks, 1):
        answer = input(f"Block {i} ({b['color']}): Free Drive the OPEN gripper down over it so the block is "
                       f"centred between the fingers, then press Enter (type s to skip this block)...")
        if answer.strip().lower() == "s":
            continue
        pixels.append(b["pixel"])
        pose = list(recv.getActualTCPPose())
        points.append([float(v) for v in pose[:3]])
        offsets.append(tcp_offset_from(pose, list(recv.getActualQ())))
        tilts.append(tilt_deg(pose[3:]))
    cv2.destroyAllWindows()
    if len(points) < 6:
        die("Need at least 6 blocks to calibrate.")
    T, px_err, mm_err, zc = solve_extrinsics(pixels, points, K)
    print("\nBlock  pixel error  position error on the table  gripper tilt")
    for i, (e, m, t) in enumerate(zip(px_err, mm_err, tilts), 1):
        print(f"{i:5d}  {e:8.1f} px  {m:8.1f} mm              {t:6.1f} deg")
    print(f"Average error {np.mean(mm_err):.1f} mm, worst {np.max(mm_err):.1f} mm. "
          f"Grip height (block centre) = {zc:.3f} m in robot coordinates.")
    if np.max(mm_err) > 20:
        print("Warning: a block was probably not centred in the gripper - consider running calibrate again.")
    if max(tilts) > 4:
        print(f"Warning: the gripper was tilted up to {max(tilts):.0f} deg. Without a fingertip TCP every degree of tilt "
              f"shifts the recorded position by about 0.3 cm per 20 cm of gripper length - keep it vertical.")
    if np.max(mm_err) > 30:
        if input("The fit is poor (worst error above 30 mm). Save it anyway? (y/N) ").strip().lower() != "y":
            die("Not saved. Check that each block number matches the block you guided the gripper to, then run calibrate again.")
    cover = cv2.contourArea(cv2.convexHull(np.array(pixels, np.float32))) / float(roi[2] * roi[3])
    print(f"The calibration blocks cover {cover * 100:.0f}% of your workspace box.")
    if cover < 0.35:
        print("Warning: the blocks were bunched together. Blocks outside their area will be refused (or worse, mis-placed). "
              "Calibrate again with blocks spread to ALL corners of the area where you want to pick, including close to the robot.")
    z_spread = np.ptp(np.array(points)[:, 2])
    if z_spread > 0.02:
        print(f"Warning: the gripper height varied by {z_spread * 100:.0f} cm between blocks; keep it level next time.")
    tcp = [float(v) for v in np.median(np.array(offsets), axis=0)]
    if np.ptp(np.array(offsets)[:, :3], axis=0).max() > 0.01:
        print("Warning: the TCP seemed to change between blocks - calibrate again with one fixed TCP.")
    print(f"TCP active during calibration (from the flange): z = {tcp[2]:.3f} m")
    save_json("hand_eye_calibration.json", {"T": T.tolist(), "block_center_z": zc, "intrinsics": list(K),
                                              "tcp_offset": tcp, "errors_mm": [float(v) for v in mm_err],
                                              "tilt_deg": [float(v) for v in tilts],
                                              "pixels": [list(map(float, p)) for p in pixels], "points": points,
                                              "mean_error_mm": float(np.mean(mm_err))})
    print("Saved hand_eye_calibration.json")
 
 
def cmd_check(args):
    """Offline report on the saved calibration and the taught HOME pose."""
    path = "hand_eye_calibration.json"
    if not os.path.exists(path):
        die("check needs hand_eye_calibration.json (written by 'calibrate').")
    data = json.load(open(path))
    T, K = np.array(data["T"]), data["intrinsics"]
    pixels, points, zc = data["pixels"], data["points"], float(data["block_center_z"])
    print("Calibration residuals (where the saved calibration puts each block vs where you guided the gripper):")
    print("Block   dx(mm)   dy(mm)   error(mm)")
    dxy = []
    for i, ((u, v), p) in enumerate(zip(pixels, points), 1):
        q = ray_plane(u, v, K, T, zc)
        d = (q[:2] - np.array(p[:2])) * 1000
        dxy.append(d)
        print(f"{i:5d}  {d[0]:7.1f}  {d[1]:7.1f}  {np.linalg.norm(d):8.1f}")
    dxy = np.array(dxy)
    errs = np.linalg.norm(dxy, axis=1)
    print(f"Average {errs.mean():.1f} mm, worst {errs.max():.1f} mm (block {int(errs.argmax()) + 1}).")
    pts = np.array(points)
    print(f"Calibration blocks were at x = {pts[:, 0].min():.2f} ... {pts[:, 0].max():.2f} m, "
          f"y = {pts[:, 1].min():.2f} ... {pts[:, 1].max():.2f} m (robot base frame).")
    verdict = "good" if errs.max() < 12 else "usable" if errs.max() < 20 else "POOR - run calibrate again"
    print(f"Calibration quality: {verdict}\n")
    if "tilt_deg" in data:
        print("Gripper tilt while calibrating (deg):", ", ".join(f"{t:.1f}" for t in data["tilt_deg"]))
    if os.path.exists(SETUP_FILE):
        setup = json.load(open(SETUP_FILE))
        tilt = tilt_deg(setup["home_pose"][3:])
        tcp = tcp_offset_from(setup["home_pose"], setup["home_q"])
        print(f"HOME tilt: {tilt:.1f} deg ({'fine' if tilt < 3 else 'too much - teach HOME again with the gripper vertical'})")
        print(f"TCP during setup (from the flange): z = {tcp[2]:.3f} m")
        cal = data.get("tcp_offset")
        if cal:
            print(f"TCP during calibration:            z = {cal[2]:.3f} m")
    if math.hypot(*(data.get("tcp_offset") or [0, 0, 0])[:3]) < 0.05:
        print("\nNo fingertip TCP was active, so every recorded position is the FLANGE position. A gripper that is a few "
              "degrees off vertical then lands several cm away from the block. Set the gripper's fingertip TCP on the "
              "pendant (Installation > TCP), then run setup and calibrate again.")
 
 
def cmd_setup(args):
    from rtde_receive import RTDEReceiveInterface
    if args.drops:                                   # re-teach only the drop positions
        setup = load_setup()
    else:
        cam = Camera()
        image, _, _ = cam.grab()
        cam.close()
        get_roi(image, reselect=True)
        print(f"Workspace saved to {ROI_FILE}.\n")
    recv = RTDEReceiveInterface(args.ip)
    print("Teach the robot with Free Drive on the pendant (Local mode). Keep the gripper pointing down.")
    if not args.drops:
        input("1) HOME: high above the table, out of the camera's view of the blocks. Press Enter to record...")
        pose, q = list(recv.getActualTCPPose()), list(recv.getActualQ())
        if tool_down(pose[3:]) < 0.95:
            die("The gripper is not pointing straight down at HOME. Teach HOME again.")
        setup = {"home_pose": pose, "home_q": q, "place": {}}
    for color in COLORS:
        while True:
            input(f"2) DROP position for {color.upper()} blocks: lower the gripper to where a block should be "
                  f"released (outside the workspace box, 0.3-0.65 m from the base). Press Enter to record...")
            p = [float(v) for v in recv.getActualTCPPose()[:3]]
            warning = drop_reach_warning(p)
            if not warning:
                break
            print(f"   {color.upper()} at x={p[0]:.3f} y={p[1]:.3f} z={p[2]:.3f}: {warning}")
        print(f"   {color.upper()} recorded: x={p[0]:.3f} y={p[1]:.3f} z={p[2]:.3f} "
              f"({math.hypot(p[0], p[1]):.2f} m from the base)")
        setup["place"][color] = p
    save_json(SETUP_FILE, setup)
    print(f"Saved {SETUP_FILE}.")
 
 
def cmd_detect(args):
    T, known_z, cal_tcp = load_calibration()
    cam = Camera()
    image, depth, K = cam.grab()
    roi = get_roi(image, args.reselect)
    setup = json.load(open(SETUP_FILE)) if os.path.exists(SETUP_FILE) else None
    tcp = cal_tcp or (tcp_offset_from(setup["home_pose"], setup["home_q"]) if setup else None)
    height_check = tcp is None or math.hypot(*tcp[:3]) > 0.05
    table_z, conf = estimate_table_z(depth, K, T, roi, known_z)
    if table_z is None:
        die("Could not measure the table height. Set TABLE_Z_OVERRIDE.")
    print(f"Table height in robot frame: {table_z:.3f} m (confidence {conf:.0%}). Q quits, S prints positions.")
    while True:
        image, depth, K = cam.grab(1)
        blocks = locate(image, depth, K, T, roi, table_z, setup, height_check)
        cv2.imshow(WIN, draw(image, blocks, banner=f"table z={table_z:.3f} m"))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            for b in blocks:
                print(f"{b['color']:6s} x={b['xyz'][0]:.3f} y={b['xyz'][1]:.3f} z={b['xyz'][2]:.3f}  {b['note']}")
            print()
        elif key == ord("q"):
            break
    cam.close()
    cv2.destroyAllWindows()
 
 
def cmd_gripper(args):
    robot = Robot(args.ip, control=False)
    for name in (OPEN_PROGRAM, CLOSE_PROGRAM, OPEN_PROGRAM):
        print("Running", name)
        robot.dash.run_program(name)
        time.sleep(1)
    robot.close()
 
 
def ask(view, auto):
    cv2.imshow(WIN, view)
    if auto:
        key = cv2.waitKey(2000) & 0xFF
        return "quit" if key == ord("q") else "skip" if key == ord("n") else "go"
    print("   Enter/Space = pick this block, N = skip it, Q = quit  (click the image window first)")
    while True:
        key = cv2.waitKey(100) & 0xFF
        if key in (13, 10, 32):
            return "go"
        if key == ord("n"):
            return "skip"
        if key == ord("q"):
            return "quit"
 
 
def cmd_run(args):
    T, known_z, cal_tcp = load_calibration()
    setup = load_setup()
    if tool_down(setup["home_pose"][3:]) < 0.95:
        die("HOME in robot_setup.json is not pointing down. Run setup again.")
    setup_tcp = tcp_offset_from(setup["home_pose"], setup["home_q"])
    if TCP_OFFSET is not None:
        tcp = TCP_OFFSET
    else:
        tcp = cal_tcp or setup_tcp
        if cal_tcp is not None and max(abs(a - b) for a, b in zip(cal_tcp[:3], setup_tcp[:3])) > 0.01:
            die(f"'setup' and 'calibrate' were recorded with different TCPs "
                f"(z = {setup_tcp[2]:.3f} m vs {cal_tcp[2]:.3f} m). Run both again with the same TCP active.")
    if math.hypot(*tcp[:3]) > 0.4:
        die(f"The recovered TCP offset {np.round(tcp[:3], 3).tolist()} is implausible. Run setup again.")
    print(f"TCP used for all moves (offset from the flange, m): x={tcp[0]:.3f} y={tcp[1]:.3f} z={tcp[2]:.3f}")
    flange_mode = math.hypot(*tcp[:3]) < 0.05
    if flange_mode:
        print("Note: your poses were recorded with the TCP at the flange. That is consistent, so it works,\n"
              "      but everything (heights too) refers to the flange, not the fingertips.\n"
              "      The depth-based height check is switched off in this mode.")
    cam = Camera()                                     # camera first: a start-up failure never touches the robot
    image, _, _ = cam.grab()
    roi = get_roi(image)
    robot = None
    try:
        robot = Robot(args.ip, tcp=tcp, check_tcp=not args.no_tcp_check)
        open(LOCK_FILE, "w").close()
        fix_owner(LOCK_FILE)
        robot.check_drops(setup)                     # report a bad drop position before anything moves
        if not args.hover:
            print("Opening the gripper...")
            robot.gripper(OPEN_PROGRAM)
        if max(abs(a - b) for a, b in zip(robot.q(), setup["home_q"])) > 0.05:
            input("The robot will now move to HOME. Keep the e-stop in reach and press Enter...")
            robot.movej(setup["home_q"])
        time.sleep(1.0)
        table_z, placed, fails, skipped, last = None, {c: 0 for c in COLORS}, {}, [], None
        shown_ignored = False
        while True:
            image, depth, K = cam.grab(6)
            if table_z is None:
                table_z, conf = estimate_table_z(depth, K, T, roi, known_z)
                if table_z is None or conf < 0.2:
                    raise RuntimeError("Could not measure the table height reliably. Set TABLE_Z_OVERRIDE.")
                if flange_mode and known_z is not None:
                    print(f"Grip height from calibration (flange level): {known_z + BLOCK_SIZE / 2:.3f} m")
                else:
                    print(f"Table height in robot frame: {table_z:.3f} m (confidence {conf:.0%})")
            blocks = locate(image, depth, K, T, roi, table_z, setup, not flange_mode)
            if locate.ignored and not shown_ignored:
                print(f"Ignoring {locate.ignored} block(s) lying within {PLACE_ZONE_RADIUS * 100:.0f} cm of a drop position.")
                shown_ignored = True
            if last is not None:                      # did the previous pick work?
                if any(b["color"] == last["color"] and np.linalg.norm(b["xyz"][:2] - last["xyz"][:2]) < 0.025
                       for b in blocks):
                    key = (last["color"], round(last["xyz"][0] / 0.03), round(last["xyz"][1] / 0.03))
                    fails[key] = fails.get(key, 0) + 1
                    placed[last["color"]] -= 1
                    print("   The block is still there - the pick failed.")
                    if fails[key] >= 2:
                        skipped.append(last["xyz"][:2])
                last = None
            for b in blocks:
                if b["ok"] and any(np.linalg.norm(b["xyz"][:2] - s) < 0.025 for s in skipped):
                    b["ok"], b["note"] = False, "skipped"
            if not blocks:
                print("No blocks left in the workspace.")
                break
            candidates = [b for b in blocks if b["ok"]]
            if not candidates:
                print("Blocks remain but none can be picked:")
                for b in blocks:
                    print(f"  {b['color']} at {b['xyz'][0]:.3f},{b['xyz'][1]:.3f}: {b['note']}")
                break
            roomy = [b for b in candidates if not b["tight"]]
            chosen = max(roomy or candidates, key=lambda b: b["clear"])
            if not roomy:
                print("   Only tightly packed blocks are left - the gripper fingers have little room.")
            x, y, z = chosen["xyz"]
            print(f"Next: {chosen['color']} block at x={x:.3f} y={y:.3f} z={z:.3f}")
            decision = ask(draw(image, blocks, chosen, f"PICK {chosen['color']}"), args.auto)
            if decision == "quit":
                break
            if decision == "skip":
                skipped.append(chosen["xyz"][:2])
                continue
            if args.hover:
                robot.hover_over(chosen, setup)
                skipped.append(chosen["xyz"][:2])
                continue
            robot.pick_and_place(chosen, table_z, setup, placed[chosen["color"]])
            placed[chosen["color"]] += 1
            last = chosen
            time.sleep(1.0)
        print("Done. Placed:", ", ".join(f"{c}={n}" for c, n in placed.items()))
        if robot.ctrl is not None and max(abs(a - b) for a, b in zip(robot.q(), setup["home_q"])) > 0.05:
            robot.movej(setup["home_q"])
        if os.path.exists(LOCK_FILE):
            os.remove(LOCK_FILE)
    except KeyboardInterrupt:
        print("\nStopped by user.")
        if robot:
            robot.stop()
        raise
    finally:
        if robot:
            robot.close()
        cam.close()
        cv2.destroyAllWindows()
 
 
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["calibrate", "check", "setup", "detect", "gripper", "run"])
    parser.add_argument("--ip", default=ROBOT_IP)
    parser.add_argument("--auto", action="store_true", help="run: do not ask before each pick")
    parser.add_argument("--no-tcp-check", action="store_true", help="run: do not verify the TCP on the robot")
    parser.add_argument("--hover", action="store_true", help="run: only hover above each block, no gripping")
    parser.add_argument("--reselect", action="store_true", help="detect: choose the workspace box again")
    parser.add_argument("--drops", action="store_true", help="setup: re-teach only the drop positions")
    args = parser.parse_args()
    code = 0
    try:
        {"calibrate": cmd_calibrate, "check": cmd_check, "setup": cmd_setup, "detect": cmd_detect, "gripper": cmd_gripper,
         "run": cmd_run}[args.command](args)
    except KeyboardInterrupt:
        code = 130
    except Exception as err:                                           # noqa: BLE001
        print(f"\nERROR: {err}")
        code = 1
    sys.stdout.flush()
    os._exit(code)
 
 
if __name__ == "__main__":
    main()
 