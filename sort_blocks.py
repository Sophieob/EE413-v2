#!/usr/bin/env python3

import argparse
import json
import math
import os
import socket
import sys
import threading
import time
 
import warnings
 
import cv2
import numpy as np
 
warnings.filterwarnings("ignore", message=".*encountered in matmul")   # silences a NumPy warning on macOS
 
# SETTINGS
ROBOT_IP = "192.168.77.2"
CALIBRATION_FILES = ["hand_eye_calibration.json", "hand_eye_calibration.npy", "hand_eye_calibration.txt"]
                                                # 4x4 camera (colour) to robot base transform in metres. 'calibrate' writes the .json
OPEN_PROGRAM = "OpenRG2_12.urp"                 # gripper programs saved on the pendant
CLOSE_PROGRAM = "CloseRG2_12.urp"
SETUP_FILE = "robot_setup.json"
ROI_FILE = "workspace_roi.json"
LOCK_FILE = ".robot_active"
 
GRIPPER_SECONDS = 3.0        # gripper program is stopped after this long (s)
BLOCK_SIZE = 0.04            # cube edge (m)
TABLE_Z_OVERRIDE = None      # table Z in the robot base frame (m). None = measure it with the camera
TCP_OFFSET = None            # e.g. [0, 0, 0.17, 0, 0, 0]. None = use the TCP from calibration / setup
GRIP_YAW_DEG = 0.0           # rotates the gripper about vertical (try 90 if the fingers close the wrong way)
TCP_Z_OFFSET = 0.0           # grip higher (+) or lower (-) than the block centre
GRIP_X_OFFSET = 0.0          # shifts every grip along robot X (+ is towards the camera on our setup)
GRIP_Y_OFFSET = 0.0          # shifts every grip along robot Y (+ is right in the image)
MAX_STACK = 4                # stack height allowed for when checking drop positions
DROP_REACH_MAX = 0.80        # max shoulder distance for a drop point and the point above it
MIN_TCP_HEIGHT = 0.010       # TCP never goes lower than this above the table
HOVER_HEIGHT = 0.15          # travel height over the blocks (raised automatically to clear cans)
PLACE_HOVER = 0.10           # hover height above the drop point
PLACE_STEP = (0.0, 0.0, BLOCK_SIZE + 0.003)   # offset for each extra block of a colour (stacks by default)
CLEARANCE = 0.07             # preferred centre distance to the nearest block
CLEARANCE_MIN = 0.055        # closer than this (gap under 1.5 cm) and the block is skipped
HOVER_TEST_HEIGHT = 0.06     # extra height for 'run --hover'
CAL_MARGIN = 0.04            # reject targets this far outside the calibrated area
PLACE_ZONE_RADIUS = 0.10     # ignore detections this close to a drop point
REACH_MIN, REACH_MAX = 0.25, 0.80   # allowed horizontal distance from the base axis
 
# ---- second object type: a can (e.g. 500 ml Monster), always standing upright
ENABLE_CAN = True
CAN_HEIGHT = 0.168           # measure your own can
CAN_GRIP_HEIGHT = 0.130      # height above the table where the fingers close. Only used if 'setup' has
                             # not saved a taught value
CAN_SEG_MIN = 0.055          # depth points higher than this count as tall objects
                             # (cube tops are at 0.04 m, so cubes don't merge into a can)
CAN_MIN_HEIGHT = 0.12        # minimum height to count as a can
CAN_MIN_AREA, CAN_MAX_AREA = 300, 25000   # can outline size in pixels
CAN_CLEARANCE_MIN = 0.09     # minimum centre distance between a can and anything else
CAN_ROW_SPACING = 0.09      # spacing between cans in row mode. The row runs away from the
                             # robot base so it doesn't run into the robot
MAX_CANS = 3                 # number of can places in row mode
CAN_RELEASE_LIFT = 0.005     # release slightly above the taught height so the can doesn't hit the table
CAN_TOP_CLEARANCE = 0.05     # fingertip clearance when passing over a can
CAN_CARRY_CLEARANCE = 0.03   # gap between a carried can and the tops of standing cans
CAN_OPEN_PROGRAM = "OpenRG2Can.urp"     # gripper programs for cans
CAN_CLOSE_PROGRAM = "CloseRG2Can.urp"
CAN_GRIPPER_SECONDS = 10.0  # max run time for the can gripper programs (s)
CAN_DROP_HOVER = 0.10       # the arm comes down to the bin drop point from this high
CAN_SAME_SPOT = 0.04         # a can still seen this close to where it was picked means the pick failed
# ---- conveyor at the red drop point, switched by a controller digital output
CONVEYOR_ENABLED = True
CONVEYOR_COLOR = "red"       # blocks of this colour go onto the belt
CONVEYOR_OUTPUT = 0          # digital output number
CONVEYOR_SECONDS = 6.0       # belt run time (s)
 
# ---- tools. Select with --tool. Each keeps its taught positions in its own setup file
TOOLS = {
    "rg2":  {"setup": "robot_setup.json",      "can_open": "OpenRG2Can.urp", "can_close": "CloseRG2Can.urp",
             "can_clearance": 0.09},
    "soft": {"setup": "robot_setup_soft.json", "can_open": "OpenSG.urp",     "can_close": "CloseSG.urp",
             "can_clearance": 0.11},     # the soft fingers spread wider around a can
}
TOOL = "rg2"
ENABLE_CUBES = True
ROBOT_IGNORE_RADIUS = 0.18   # a tall object this close to the base axis is the robot itself
CAN_DEPTH_AGREE = 0.08      # max disagreement between the outline position and the depth position of a can.
                             # Background things like boxes and frames fail this
ROBOT_POINT_RADIUS = 0.13    # depth points this close to the base axis belong to the robot column. They are
                             # removed before outlining so a can next to the base doesn't merge with it
CAN_ROI_EXTRA_PX = 150       # extra pixels searched above the workspace box, because a can's top
                             # can stick out above it
 
SPEED_FAST, ACC_FAST = 0.25, 0.6    # m/s, m/s^2
SPEED_SLOW, ACC_SLOW = 0.06, 0.3    # descending and releasing
JOINT_SPEED, JOINT_ACC = 0.5, 0.8   # rad/s, rad/s^2

COLORS = {
    "red":    [((0, 130, 60), (8, 255, 255)), ((170, 130, 60), (179, 255, 255))],
    "yellow": [((14, 100, 90), (35, 255, 255))],
    "blue":   [((100, 90, 25), (135, 255, 200))],
}
MIN_AREA, MAX_AREA = 250, 8000
EXIT_CAMERA = 75
WIN = "UR5e sorting"
KERNEL = np.ones((5, 5), np.uint8)
CAL_HULL = None          # outline of the calibration points in robot (x, y)
CAL_PIXEL_HULL = None    # the same outline in image pixels
 
# utilities
def die(message, code=1):
    print(message, flush=True)
    sys.stdout.flush()
    os._exit(code)           # skip normal shutdown, RealSense can crash on exit on macOS
 
 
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
    """Return (T, table_z, tcp). T maps the camera (colour) frame to the robot base frame, in metres.
    table_z and tcp are only filled in if the file came from 'calibrate', otherwise they are None."""
    path = next((f for f in CALIBRATION_FILES if os.path.exists(f)), None)
    if path is None:
        die("No calibration file found. Run ./run_sorting.sh calibrate, or save your own 4x4 camera->base "
            "matrix as hand_eye_calibration.npy / .json / .txt")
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
        die(f"Found {T.size} numbers in {path}, but the calibration must be a 4x4 matrix.")
    T = T.reshape(4, 4)
    R = T[:3, :3]
    if np.linalg.norm(R @ R.T - np.eye(3)) > 0.05 or abs(np.linalg.det(R) - 1) > 0.05:
        die(f"The matrix in {path} does not contain a valid rotation.")
    if np.linalg.norm(T[:3, 3]) > 5:
        print("Translation looks like it is in mm, converting to m.")
        T[:3, 3] /= 1000.0
    print(f"Loaded calibration from {path}")
    return T, table_z, tcp
 
 
def load_setup():
    if not os.path.exists(SETUP_FILE):
        die(f"'{SETUP_FILE}' is missing. Run:  ./run_sorting.sh setup" + (" --tool soft" if TOOL == "soft" else ""))
    s = json.load(open(SETUP_FILE))
    for key in ("home_pose", "home_q", "place"):
        if key not in s:
            die(f"'{SETUP_FILE}' is incomplete, run setup again.")
    flags = " --tool soft" if TOOL == "soft" else ""
    for c in (COLORS if ENABLE_CUBES else ()):
        if c not in s["place"]:
            die(f"No drop position saved for {c}, run setup again.")
    if ENABLE_CAN and "can" not in s["place"]:
        die(f"No can position in {SETUP_FILE}. Run:  ./run_sorting.sh setup --drops{flags}")
    return s
 
 
def travel_height():
    """Fingertip height above the table for moving across the workspace, high enough for cubes and cans."""
    return max(HOVER_HEIGHT, CAN_HEIGHT + CAN_TOP_CLEARANCE) if ENABLE_CAN else HOVER_HEIGHT
 
 
def can_grip_height(setup):
    """Flange height above the calibrated table level for gripping a can (taught in setup)."""
    return float((setup or {}).get("can_grip_height", CAN_GRIP_HEIGHT))
 
 
def tool_offset(setup):
    """Extra flange height needed so this tool's tips sit where the RG2's would.
    Zero for the RG2. 'setup --tool soft' measures it by touching the table."""
    return float((setup or {}).get("tool_z_offset", 0.0))
 
 
def configure(args):
    """Apply --cubes / --cans / --tool."""
    global TOOL, ENABLE_CUBES, ENABLE_CAN, SETUP_FILE, CAN_OPEN_PROGRAM, CAN_CLOSE_PROGRAM, CAN_CLEARANCE_MIN
    TOOL = args.tool
    if TOOL == "soft":
        if args.cubes:
            die("The soft gripper is for cans only. Use --cans --tool soft (cubes need the RG2).")
        ENABLE_CUBES, ENABLE_CAN = False, True
    elif args.cubes or args.cans:
        ENABLE_CUBES, ENABLE_CAN = args.cubes, args.cans
    t = TOOLS[TOOL]
    SETUP_FILE, CAN_OPEN_PROGRAM, CAN_CLOSE_PROGRAM = t["setup"], t["can_open"], t["can_close"]
    CAN_CLEARANCE_MIN = t["can_clearance"]
    what = " and ".join(n for n, on in (("cubes", ENABLE_CUBES), ("cans", ENABLE_CAN)) if on)
    print(f"Tool: {TOOL.upper()}, handling {what}, positions from {SETUP_FILE}")
 
 
def rotvec_to_R(rv):
    return cv2.Rodrigues(np.array(rv, float).reshape(3, 1))[0]
 
 
def tool_down(rv):
    return float(rotvec_to_R(rv)[:, 2] @ np.array([0, 0, -1.0]))     # 1.0 means straight down
 
 
# UR5e kinematics (standard DH). Used to work out which TCP the taught poses were recorded with.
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
    """Flange-to-TCP offset that was active when the robot reported `pose` at joints `q`."""
    T_tcp = np.eye(4)
    T_tcp[:3, :3], T_tcp[:3, 3] = rotvec_to_R(pose[3:]), pose[:3]
    off = np.linalg.inv(fk_flange(q)) @ T_tcp
    return [float(v) for v in (*off[:3, 3], *cv2.Rodrigues(off[:3, :3])[0].ravel())]
 
 
def tilt_deg(rv):
    """Angle between the tool axis and straight down."""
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
    """Point where the camera ray through pixel (u, v) hits the plane z = plane_z."""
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
    if known is not None:                       # measured during calibration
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
    """Pixels of a circle of `radius` m around the base axis at height `z`, used to draw the reach limit."""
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
 
 
def project(K, T, point):
    """Pixel (u, v) of a robot-frame point, or None if it is behind the camera."""
    fx, fy, cx, cy = K
    Tcb = np.linalg.inv(T)
    c = Tcb[:3, :3] @ np.array(point, float) + Tcb[:3, 3]
    return None if c[2] <= 0 else (fx * c[0] / c[2] + cx, fy * c[1] / c[2] + cy)
 
 
def in_box(pixel, roi):
    if pixel is None:
        return False
    x0, y0, w, h = roi
    return x0 <= pixel[0] <= x0 + w and y0 <= pixel[1] <= y0 + h
 
 
def find_cans(depth, K, T, roi):
    """Find tall objects in the workspace from depth. Results look like detect()'s, with color "can".

    Every depth pixel is converted to a height above the table. The table height is taken from the depth
    image, so this also works with a flange-level calibration. Points higher than CAN_SEG_MIN make up
    the outline of the can. A standing cylinder seen this way is symmetric about its axis, so, as with
    the cubes, the outline centroid is where the centre of the can appears in the image."""
    table, conf = estimate_table_z(depth, K, T, roi)
    if table is None:
        return []
    x0, y0, w, h = roi
    x1, y1 = min(x0 + w, depth.shape[1]), min(y0 + h, depth.shape[0])
    x0, y0 = max(x0, 0), max(y0 - CAN_ROI_EXTRA_PX, 0)
    vs, us = np.mgrid[y0:y1:2, x0:x1:2]                       # every second pixel is enough
    z = depth[vs, us]
    ok = (z > 0.2) & (z < 3.0)
    height = np.full(z.shape, -1.0)
    xyz = to_base(us[ok].astype(float), vs[ok].astype(float), z[ok].astype(float), K, T)
    keep = np.hypot(xyz[0], xyz[1]) > ROBOT_POINT_RADIUS           # drop the robot's own base column
    height[ok] = np.where(keep, xyz[2] - table, -1.0)
    px, py = np.full(z.shape, np.nan), np.full(z.shape, np.nan)
    px[ok], py[ok] = xyz[0], xyz[1]
    band = (height > CAN_SEG_MIN) & (height < CAN_HEIGHT + 0.05)
    # Depth edges between a near and a far object produce 'flying' pixels.
    # Remove them so they can't join two objects into one.
    zz = np.where(ok, z, np.nan)
    edge = np.zeros(z.shape, bool)
    for dy, dx in ((0, 1), (1, 0)):
        a, b = zz[: zz.shape[0] - dy, : zz.shape[1] - dx], zz[dy:, dx:]
        jump = np.abs(a - b) > 0.03
        edge[: zz.shape[0] - dy, : zz.shape[1] - dx] |= jump
        edge[dy:, dx:] |= jump
    band &= ~edge
    cans = []
    if band.sum() < 20:
        return cans
    # Cluster tall points by where they really are on the table (1 cm grid, top view).
    # A can and a box can overlap in the image while being 20 cm apart.
    bx, by = px[band], py[band]
    gx, gy = np.floor((bx - bx.min()) / 0.01).astype(int), np.floor((by - by.min()) / 0.01).astype(int)
    counts = np.zeros((gy.max() + 1, gx.max() + 1), np.int32)
    np.add.at(counts, (gy, gx), 1)
    occupied = cv2.dilate((counts >= 2).astype(np.uint8), np.ones((3, 3), np.uint8))
    n_groups, groups = cv2.connectedComponents(occupied)
    point_group = np.where(counts[gy, gx] >= 2, groups[gy, gx], 0)
    group_img = np.zeros(z.shape, np.int32)
    group_img[band] = point_group
    for g in range(1, n_groups):
        mask = (group_img == g).astype(np.uint8) * 255
        if cv2.countNonZero(mask) < 15:
            continue
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(contours, key=cv2.contourArea)
        full = cv2.convexHull(c) * 2 + np.array([x0, y0])      # back to full resolution, the hull fills holes
        area = cv2.contourArea(full)
        if not CAN_MIN_AREA <= area <= CAN_MAX_AREA:
            continue
        sel = group_img == g
        tallest = np.percentile(height[sel], 95)
        if tallest < CAN_MIN_HEIGHT:
            continue                                              # too short to be a can
        m = cv2.moments(full)
        cans.append({"color": "can", "contour": full.astype(np.int32), "area": area, "height": float(tallest),
                     "depth_xy": np.array([np.nanmedian(px[sel]), np.nanmedian(py[sel])]),
                     "pixel": (m["m10"] / m["m00"], m["m01"] / m["m00"])})
    return cans
 
 
def locate(image, depth, K, T, roi, table_z, setup=None, height_check=True):
    """Detect the objects and work out where each one is relative to the robot base.

    A cube is symmetric, so the centroid of its outline is the image of its centre. That centre is
    BLOCK_SIZE/2 above the table, so intersecting the camera ray with that plane gives the position
    without relying on noisy depth."""
    blocks = []
    zones = drop_zones(setup) if setup else []
    locate.ignored = 0
    locate.dropped = []                                          # tall objects that were rejected as cans
    locate.ring = reach_ring_pixels(K, T, table_z + BLOCK_SIZE / 2, REACH_MIN)
    cans = find_cans(depth, K, T, roi) if ENABLE_CAN and depth is not None else []
    cubes = [b for b in (detect(image, roi) if ENABLE_CUBES else [])   # coloured print on a can is not a cube
             if not any(cv2.pointPolygonTest(c["contour"], (float(b["pixel"][0]), float(b["pixel"][1])), False) >= 0
                        for c in cans)]
    for b in cans + cubes:
        is_can = b["color"] == "can"
        mid = (CAN_SEG_MIN + CAN_HEIGHT) / 2 if is_can else BLOCK_SIZE / 2
        p = ray_plane(*b["pixel"], K, T, table_z + mid)
        if p is None:
            continue
        if is_can and math.hypot(p[0], p[1]) < ROBOT_IGNORE_RADIUS:
            locate.dropped.append((p, "next to the robot base"))
            continue                                              # robot base
        if is_can and np.linalg.norm(p[:2] - b["depth_xy"]) > CAN_DEPTH_AGREE:
            locate.dropped.append((p, f"depth puts it {np.linalg.norm(p[:2] - b['depth_xy']) * 100:.0f} cm away"))
            continue                                              # the depth says it is somewhere else, away from the workspace
        if is_can and not in_box(project(K, T, [p[0], p[1], table_z]), roi):
            locate.dropped.append((p, "stands outside the workspace box"))
            continue                                              # its foot is outside the box (background, people), so not a can
        if any(np.linalg.norm(p[:2] - z) < PLACE_ZONE_RADIUS for z in zones):
            locate.ignored += 1                                   # already sorted
            continue
        b["xyz"], b["note"], b["table_z"] = p, "", table_z
        b["grasp_z"] = (table_z + can_grip_height(setup) if is_can
                        else max(float(p[2]) + TCP_Z_OFFSET, table_z + MIN_TCP_HEIGHT))
        if height_check and not is_can:   # needs depth that matches the calibration (flange-level poses skip this)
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
        b["clear"], crowded = 9.9, None
        for o in blocks:
            if o is b:
                continue
            d = float(np.linalg.norm(b["xyz"][:2] - o["xyz"][:2]))
            b["clear"] = min(b["clear"], d)
            need = CAN_CLEARANCE_MIN if "can" in (b["color"], o["color"]) else CLEARANCE_MIN
            if d < need:
                crowded = d if crowded is None else min(crowded, d)
        roomy = CAN_CLEARANCE_MIN + 0.02 if b["color"] == "can" else CLEARANCE
        b["tight"] = b["clear"] < roomy                  # still pickable, but roomier ones go first
        if not b["note"] and crowded is not None:
            b["note"] = f"too close ({crowded * 100:.1f}cm)"
        b["ok"] = b["note"] == ""
    return blocks
 
 
def draw(image, blocks, chosen=None, banner=None):
    out = image.copy()
    if CAL_PIXEL_HULL is not None:
        cv2.polylines(out, [CAL_PIXEL_HULL.astype(np.int32)], True, (255, 255, 0), 1, cv2.LINE_AA)
    ring = getattr(locate, "ring", None)
    if ring is not None and len(ring) > 1:            # anything inside the orange circle is too close to the robot
        cv2.polylines(out, [ring], False, (0, 140, 255), 2, cv2.LINE_AA)
    if banner is not None or CAL_PIXEL_HULL is not None:
        h = out.shape[0]
        cv2.putText(out, "cyan = calibrated area   orange = too close to robot (inside)", (6, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    for b in blocks:
        u, v = int(b["pixel"][0]), int(b["pixel"][1])
        if b["color"] == "can":                       # label cans at the top so cube labels don't cover it
            v = int(b["contour"][:, 0, 1].min()) - 22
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
    roi = cv2.selectROI("draw a box around the blocks' workspace, then ENTER", image, showCrosshair=False)
    cv2.destroyAllWindows()
    if roi[2] == 0 or roi[3] == 0:
        die("You didn't select a workspace.")
    roi = tuple(int(v) for v in roi)
    save_json(ROI_FILE, roi)
    return roi
 
 
# ============================================================== robot
def place_poses(setup, color, n, rv):
    """Return (hover pose, drop pose) for block number n of a colour, counting from 0."""
    px, py, pz = setup["place"][color][:3]
    px, py, pz = px + PLACE_STEP[0] * n, py + PLACE_STEP[1] * n, pz + PLACE_STEP[2] * n
    return [px, py, pz + PLACE_HOVER, *rv], [px, py, pz, *rv]
 
 
def can_slot(setup, n):
    """(x, y, z) of can place n: the taught spot first, then further out along the line from the base."""
    x, y, z = setup["place"]["can"][:3]
    r = math.hypot(x, y)
    ux, uy = (x / r, y / r) if r > 1e-6 else (1.0, 0.0)
    return x + ux * CAN_ROW_SPACING * n, y + uy * CAN_ROW_SPACING * n, z
 
 
def can_poses(setup, n, rv):
    """Return (above, release, clear) poses for can number n.
    Bin mode (current setup): every can is released at the taught point over the bin.
    Row mode (older setup files): the taught point is the grip height around an upright can, the cans are
    set down in a line and all heights are worked out from that point."""
    if setup.get("can_bin"):
        x, y, z = setup["place"]["can"][:3]
        return [x, y, z + CAN_DROP_HOVER, *rv], [x, y, z, *rv], [x, y, z + CAN_DROP_HOVER, *rv]
    sx, sy, sz = can_slot(setup, n)
    tip = can_grip_height(setup) - tool_offset(setup)            # fingertip height above the table when gripping
    carry = sz + CAN_HEIGHT + CAN_CARRY_CLEARANCE                # a carried can clears the standing ones
    clear = sz + (CAN_HEIGHT - tip) + CAN_TOP_CLEARANCE           # empty gripper clears the can lid
    return [sx, sy, carry, *rv], [sx, sy, sz + CAN_RELEASE_LIFT, *rv], [sx, sy, clear, *rv]
 
 
def drop_zones(setup):
    """(x, y) of every drop point. Anything detected near one has already been sorted."""
    zones = [np.array(setup["place"][c][:2]) for c in COLORS if c in setup["place"]]
    if ENABLE_CAN and "can" in setup["place"]:
        zones += [np.array(can_slot(setup, n)[:2]) for n in range(1 if setup.get("can_bin") else MAX_CANS)]
    return zones
 
 
def shoulder_distance(p):
    """Straight-line distance from the UR5e shoulder joint to a point, as a rough reach test."""
    return math.sqrt(p[0] ** 2 + p[1] ** 2 + (p[2] - _DH_D[0]) ** 2)
 
 
def drop_problem(color, n, what, pose):
    x, y, z = pose[:3]
    which = (("first can" if n == 0 else f"can no. {n + 1} in the row") if color == "can"
             else "first block" if n == 0 else f"block no. {n + 1} on the stack")
    hint = ("too far from the robot - choose a spot closer in" if shoulder_distance(pose) > DROP_REACH_MAX
            else "too close to the robot base - choose a spot further out" if math.hypot(x, y) < 0.20
            else "check the pendant's safety planes / tool limits, or choose a more central spot")
    return (f"  {color.upper()} {what} ({which}) at x={x:.3f} y={y:.3f} z={z:.3f} is outside the robot's safety "
            f"limits: {math.hypot(x, y):.2f} m out from the base, {shoulder_distance(pose):.2f} m from the shoulder "
            f"-> {hint}")
 
 
def drop_reach_warning(p, above=None):
    """Quick check right after a drop position is taught. Returns a warning, or '' if it looks fine.
    `above` is how far over the point the arm must also reach (default: a full stack of cubes)."""
    above = PLACE_HOVER + PLACE_STEP[2] * (MAX_STACK - 1) if above is None else above
    top = [p[0], p[1], p[2] + above]
    if shoulder_distance(top) > DROP_REACH_MAX:
        return (f"this spot is {math.hypot(p[0], p[1]):.2f} m out from the base - the arm cannot reach "
                f"{above * 100:.0f} cm above it. Choose a spot closer to the robot.")
    if math.hypot(p[0], p[1]) < 0.20:
        return "this spot is too close to the robot base. Choose a spot further out."
    return ""
 
 
class Dashboard:
    """Small client for the UR Dashboard server (port 29999), used to run the gripper .urp programs."""
 
    def __init__(self, ip, port=29999, timeout=10):
        self.sock = socket.create_connection((ip, port), timeout=timeout)
        self._line()                                              # greeting line
 
    def _line(self):
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = self.sock.recv(1)
            if not chunk:
                raise ConnectionError("Lost the Dashboard connection")
            buf += chunk
        return buf.decode(errors="replace").strip()
 
    def cmd(self, text):
        self.sock.sendall((text + "\n").encode())
        return self._line()
 
    def remote(self):
        return self.cmd("is in remote control").strip().lower() == "true"
 
    def run_program(self, name, max_seconds=None):
        """Run a .urp program once. It is stopped after max_seconds, so a looping program does no harm."""
        max_seconds = GRIPPER_SECONDS if max_seconds is None else max_seconds
        stem = os.path.splitext(name)[0].lower()
        reply = self.cmd(f"load {name}")
        if not reply.lower().startswith("loading program"):
            raise RuntimeError(f"Robot could not load '{name}': {reply}")
        t0 = time.time()
        while stem not in self.cmd("get loaded program").lower():
            if time.time() - t0 > 10:
                raise RuntimeError(f"Timed out loading '{name}'")
            time.sleep(0.2)
        reply = self.cmd("play")
        if not reply.lower().startswith("starting program"):
                raise RuntimeError(f"'{name}' did not start: {reply} (is the pendant in Remote Control mode?)")
        t0, seen = time.time(), False
        while True:
            running = "true" in self.cmd("running").lower()
            seen = seen or running
            if seen and not running:
                return                                            # program ended on its own
            if not seen and time.time() - t0 > 2.5:
                return                                            # very short program, already done
            if time.time() - t0 > max_seconds:
                print(f"   '{name}' still running after {max_seconds:.0f} s, stopping it.")
                self.cmd("stop")                                  # looping forever or slower than expected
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
        self.last_program = None                                   # last gripper program run (tells us how far open it is)
        self.io, self.belt_timer, self.belt_until = None, None, 0.0
        self.belt_lock = threading.Lock()
        self.recv = RTDEReceiveInterface(ip)
        self.dash = Dashboard(ip)
        self.ctrl = None
        try:
            self.check_ready()
            if control:
                self.dash.cmd("stop")        # a control script left from an earlier run would hold the registers
                time.sleep(0.5)
                self._connect_ctrl()
        except Exception:
            self.close()
            raise
 
    def check_ready(self):
        if self.recv.getRobotMode() != 7:
            raise RuntimeError("Robot is not RUNNING. Power it on and release the brakes on the pendant.")
        if self.recv.getSafetyMode() not in (1, 2):
            raise RuntimeError("Robot is in a protective or emergency stop. Clear it on the pendant.")
        if not self.dash.remote():
            raise RuntimeError("Set the pendant to Remote Control (top right) and try again.")
 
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
        """Start the control script and set the TCP that the taught poses used.
        Loading a .urp can change the active TCP, so this runs again after every gripper action."""
        from rtde_control import RTDEControlInterface
        for attempt in (1, 2):
            try:
                self.ctrl = RTDEControlInterface(self.ip)
                break
            except RuntimeError as err:
                if "already in use" not in str(err):
                    raise
                if attempt == 1:
                    print("RTDE registers busy. Stopping any leftover script and trying again...")
                    self.dash.cmd("stop")
                    time.sleep(3)
                    continue
                raise RuntimeError(
                    "RTDE registers are still in use. Check these in order:\n"
                    "  1. Nothing else is connected to the robot (another copy of this script, a URCap, ...).\n"
                    "  2. On the pendant, go to Installation > Fieldbus, disable EtherNet/IP (also PROFINET / MODBUS "
                    "if on) and save the installation.\n"
                    "  3. Still failing? Power the robot off and on, then run again.") from err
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
                raise RuntimeError(f"Robot rejected TCP {np.round(self.tcp[:3], 3).tolist()} "
                                   f"(it reports {np.round(active[:3], 3).tolist()}). Not moving. "
                                   f"Only use --no-tcp-check if you are sure the TCP is correct.")
        except Exception:
            self._drop_ctrl()                       # don't leave a control script running after a failure
            raise
 
    def gripper(self, program):
        """Run a .urp gripper program. The RTDE control script has to be stopped while it runs."""
        if self.ctrl is not None:
            self._drop_ctrl()
            time.sleep(0.5)
        slow = program in (CAN_OPEN_PROGRAM, CAN_CLOSE_PROGRAM)
        self.dash.run_program(program, CAN_GRIPPER_SECONDS if slow else None)
        self.last_program = program
        time.sleep(0.3)
        self._connect_ctrl()
 
    def _io(self):
        if self.io is None:
            from rtde_io import RTDEIOInterface
            self.io = RTDEIOInterface(self.ip)
        return self.io
 
    def _belt(self, on):
        with self.belt_lock:
            if not self._io().setStandardDigitalOut(CONVEYOR_OUTPUT, bool(on)):
                print(f"   Warning: couldn't turn DO{CONVEYOR_OUTPUT} {'on' if on else 'off'}.")
 
    def start_conveyor(self, seconds=CONVEYOR_SECONDS):
        """Turn the belt on now and off after `seconds`. The robot does not wait for it."""
        if self.belt_timer is not None:
            self.belt_timer.cancel()
        self._belt(True)
        self.belt_until = time.time() + seconds
        print(f"   Conveyor running for {seconds:.0f} s (DO{CONVEYOR_OUTPUT}).")
        self.belt_timer = threading.Timer(seconds, self._belt, args=(False,))
        self.belt_timer.daemon = True
        self.belt_timer.start()
 
    def wait_conveyor(self):
        """Block until the belt has stopped, so nothing is placed on a moving belt."""
        left = self.belt_until - time.time()
        if left > 0:
            print(f"   Waiting {left:.1f} s for the belt to stop...")
            time.sleep(left + 0.2)
 
    def stop_conveyor(self):
        if self.belt_timer is not None:
            self.belt_timer.cancel()
            self.belt_timer = None
        if self.io is not None:
            try:
                self._belt(False)
            except Exception:
                pass
 
    def open_for(self, program):
        """Open the gripper with `program` if it wasn't the last one run (cubes and cans open to different
        widths). Called while the arm is still at HOME, before it heads to the object."""
        if self.last_program != program:
            self.gripper(program)
 
    def q(self):
        return list(self.recv.getActualQ())
 
    def movel(self, pose, slow=False):
        speed, acc = (SPEED_SLOW, ACC_SLOW) if slow else (SPEED_FAST, ACC_FAST)
        if not self.ctrl.moveL([float(v) for v in pose], speed, acc):
            raise RuntimeError("moveL failed (protective stop or pose out of reach)")
 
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
        """Check each drop position, and the points above it for up to MAX_STACK blocks, before the arm moves.
        A bad position is then reported by colour instead of failing halfway through a pick."""
        rv = grip_rotvec(setup["home_pose"][3:])
        problems = []
        for color in (COLORS if ENABLE_CUBES else ()):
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
        if ENABLE_CAN:
            for n in range(1 if setup.get("can_bin") else MAX_CANS):
                for pose, what in zip(can_poses(setup, n, rv), ("point above the can place", "can release point",
                                                                 "point above the placed can")):
                    try:
                        self.validate(pose, what)
                    except RuntimeError:
                        problems.append(drop_problem("can", n, what, pose))
                        break
                else:
                    continue
                break
        if problems:
            raise RuntimeError("These drop positions can't be used:\n" + "\n".join(problems) +
                               "\nTeach them again with:  ./run_sorting.sh setup --drops" +
                               (" --tool soft" if TOOL == "soft" else "") + "   (workspace box and HOME are kept)")
        parts = ([f"{', '.join(COLORS)} (checked for stacks of {MAX_STACK})"] if ENABLE_CUBES else []) + \
                ([("the can bin" if setup.get("can_bin") else f"the can ({MAX_CANS} places)")] if ENABLE_CAN else [])
        print("Drop positions are fine for " + " and ".join(parts) + ".")
 
    def validate_cycle(self, poses, color, n_placed):
        for pose, what in poses:
            try:
                self.validate(pose, what)             # nothing moves unless every pose in the cycle is valid
            except RuntimeError as err:
                if "drop" in what or "can place" in what or "release" in what:
                    raise RuntimeError(drop_problem(color, n_placed, what, pose) +
                                       "\nTeach it again with:  ./run_sorting.sh setup --drops") from err
                raise
 
    def pick_and_place(self, block, table_z, setup, n_placed):
        if block["color"] == "can":
            return self.pick_and_place_can(block, table_z, setup, n_placed)
        x, y, _ = (float(v) for v in block["xyz"])
        x, y = x + GRIP_X_OFFSET, y + GRIP_Y_OFFSET
        rv = grip_rotvec(setup["home_pose"][3:])
        z_grasp = block["grasp_z"]
        z_travel = table_z + travel_height()                   # high enough to pass over standing cans
        color = block["color"]
        on_belt = CONVEYOR_ENABLED and color == CONVEYOR_COLOR
        if on_belt:
            n_placed = 0                                       # the belt carries each block away, so never stack
        above, down = [x, y, z_travel, *rv], [x, y, z_grasp, *rv]
        p_hover, p_down = place_poses(setup, color, n_placed, rv)
        p_travel = [p_hover[0], p_hover[1], max(z_travel, p_hover[2]), *rv]
        self.validate_cycle(((above, "the point above the block"), (down, "the grasp pose"),
                             (p_travel, f"the travel point above the {color.upper()} drop position"),
                             (p_hover, f"the point above the {color.upper()} drop position"),
                             (p_down, f"the {color.upper()} drop position")), color, n_placed)
        self.open_for(OPEN_PROGRAM)
        self.movel(above)
        self.movel(down, slow=True)
        self.gripper(CLOSE_PROGRAM)
        self.movel(above, slow=True)
        self.movel(p_travel)
        self.movel(p_hover)
        if on_belt:
            self.wait_conveyor()
        self.movel(p_down, slow=True)
        self.gripper(OPEN_PROGRAM)
        self.movel(p_hover, slow=True)
        if on_belt:
            self.start_conveyor()                              # gripper is clear of the block now
        self.movel(p_travel)
        self.movej(setup["home_q"])
 
    def pick_and_place_can(self, can, table_z, setup, n_placed):
        """Come down over the top of the can, close at grip height, lift until the bottom clears other cans,
        then take it to the bin (or the next place in the row), release and rise."""
        x, y, _ = (float(v) for v in can["xyz"])
        x, y = x + GRIP_X_OFFSET, y + GRIP_Y_OFFSET
        rv = grip_rotvec(setup["home_pose"][3:])
        grip = can_grip_height(setup)
        tip_table = table_z + tool_offset(setup)                 # flange height that puts this tool's tips on the table
        above = [x, y, tip_table + max(travel_height(), CAN_HEIGHT + CAN_TOP_CLEARANCE), *rv]
        down = [x, y, table_z + grip, *rv]                       # exactly the taught grip height
        lifted = [x, y, table_z + grip + CAN_HEIGHT + CAN_CARRY_CLEARANCE, *rv]
        s_above, s_release, s_clear = can_poses(setup, n_placed, rv)
        if setup.get("can_bin"):                                # carry the can high, then come down onto the bin
            s_above = [s_above[0], s_above[1], max(s_above[2], lifted[2]), *rv]
            s_clear = [s_clear[0], s_clear[1], max(s_clear[2], lifted[2]), *rv]
        self.validate_cycle(((above, "the point above the can"), (down, "the can grasp pose"),
                             (lifted, "the can lift point"), (s_above, "the point above the can place"),
                             (s_release, "the can release point"), (s_clear, "the point above the placed can")),
                            "can", n_placed)
        self.open_for(CAN_OPEN_PROGRAM)
        self.movel(above)
        self.movel(down, slow=True)
        self.gripper(CAN_CLOSE_PROGRAM)
        self.movel(lifted, slow=True)
        self.movel(s_above)
        self.movel(s_release, slow=True)
        self.gripper(CAN_OPEN_PROGRAM)
        self.movel(s_clear, slow=True)
        self.movej(setup["home_q"])
 
    def hover_over(self, block, setup):
        """Move just above where the block is thought to be, wait, then go home. Does not grip."""
        x, y, _ = (float(v) for v in block["xyz"])
        x, y = x + GRIP_X_OFFSET, y + GRIP_Y_OFFSET
        rv = grip_rotvec(setup["home_pose"][3:])
        tz = block["table_z"] + tool_offset(setup)             # flange height for this tool's tips on the table
        above = [x, y, tz + travel_height(), *rv]              # come in from above, never sideways into a can
        if block["color"] == "can":
            tip = can_grip_height(setup) - tool_offset(setup)
            pose = [x, y, tz + max(tip + HOVER_TEST_HEIGHT, CAN_HEIGHT + 0.02), *rv]
        else:
            pose = [x, y, block["grasp_z"] + HOVER_TEST_HEIGHT, *rv]
        self.validate(above, "the point above the hover point")
        self.validate(pose, "the hover point")
        self.movel(above)
        self.movel(pose)
        input(f"Gripper is above the expected position of the {block['color']} object "
              f"(x={x:.3f} y={y:.3f}). Check from the top and side that it is over the block, then press Enter to go home...")
        self.movej(setup["home_q"])
 
    def stop(self):
        try:
            self.ctrl.stopL(2.0)
        except Exception:
            pass
 
    def close(self):
        self.stop_conveyor()                                   # never leave the belt running
        if self.ctrl is not None:
            try:
                self.ctrl.stopScript()
            except Exception:
                pass
        if self.io is not None:
            try:
                self.io.disconnect()
            except Exception:
                pass
        self.dash.close()
 
 
# ============================================================== commands
def solve_extrinsics(pixels, points, K):
    """Solve the camera pose (PnP) from pixels of points with known robot-base coordinates.
    Returns T (camera -> base), pixel errors, errors in mm on the block-centre plane, and that plane's z."""
    fx, fy, cx, cy = K
    cam = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
    obj = np.array(points, np.float64).reshape(-1, 1, 3)
    img = np.array(pixels, np.float64).reshape(-1, 1, 2)
    ok, rvec, tvec = cv2.solvePnP(obj, img, cam, None, flags=getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_ITERATIVE))
    if not ok:
        raise RuntimeError("Could not solve the calibration. Are the blocks spread out?")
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
    """Calibrate camera to robot. The camera finds the blocks, you guide the open gripper over each one,
    and the robot reports its position. No checkerboard required."""
    from rtde_receive import RTDEReceiveInterface
    cam = Camera()
    image, _, K = cam.grab()
    roi = get_roi(image)
    print("\nPlace 8 blocks across the whole workspace (mixed colours, not touching, not stacked).")
    print("Keep the arm out of the camera view.")
    input("Press Enter to take the picture...")
    image, _, K = cam.grab(8)
    cam.close()
    blocks = sorted(detect(image, roi), key=lambda b: (round(b["pixel"][1] / 40), b["pixel"][0]))
    if len(blocks) < 6:
        die(f"Found only {len(blocks)} blocks, need 6 or more (8 is better). Check lighting and the workspace box.")
    view = image.copy()
    for i, b in enumerate(blocks, 1):
        cv2.drawContours(view, [b["contour"]], -1, (0, 255, 0), 2)
        cv2.putText(view, str(i), (int(b["pixel"][0]) - 8, int(b["pixel"][1]) + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite("calibration_blocks.png", view)
    fix_owner("calibration_blocks.png")
    cv2.imshow(WIN, view)
    cv2.waitKey(500)
    print(f"\nFound {len(blocks)} blocks. Their numbers are on screen and in calibration_blocks.png. Don't move them.")
    print("Set the gripper fingertip TCP on the pendant, then use Free Drive (Local mode).")
    recv = RTDEReceiveInterface(args.ip)
    pixels, points, offsets, tilts = [], [], [], []
    for i, b in enumerate(blocks, 1):
        answer = input(f"Block {i} ({b['color']}): Free Drive the OPEN gripper down until the block is "
                       f"centred between the fingers, then press Enter (s to skip)...")
        if answer.strip().lower() == "s":
            continue
        pixels.append(b["pixel"])
        pose = list(recv.getActualTCPPose())
        points.append([float(v) for v in pose[:3]])
        offsets.append(tcp_offset_from(pose, list(recv.getActualQ())))
        tilts.append(tilt_deg(pose[3:]))
    cv2.destroyAllWindows()
    if len(points) < 6:
        die("Calibration needs at least 6 blocks.")
    T, px_err, mm_err, zc = solve_extrinsics(pixels, points, K)
    print("\nBlock  pixel error  position error on the table  gripper tilt")
    for i, (e, m, t) in enumerate(zip(px_err, mm_err, tilts), 1):
        print(f"{i:5d}  {e:8.1f} px  {m:8.1f} mm              {t:6.1f} deg")
    print(f"Mean error {np.mean(mm_err):.1f} mm, max {np.max(mm_err):.1f} mm. "
          f"Grip height (block centre) = {zc:.3f} m in the robot frame.")
    if np.max(mm_err) > 20:
        print("Warning: one block was probably off centre in the gripper. Consider calibrating again.")
    if max(tilts) > 4:
        print(f"Warning: gripper tilt reached {max(tilts):.0f} deg. Without a fingertip TCP each degree moves the "
              f"recorded position about 0.3 cm per 20 cm of gripper length, so keep it vertical.")
    if np.max(mm_err) > 30:
        if input("Poor fit (max error over 30 mm). Save anyway? (y/N) ").strip().lower() != "y":
            die("Nothing saved. Check the block numbers match the blocks you touched, then calibrate again.")
    cover = cv2.contourArea(cv2.convexHull(np.array(pixels, np.float32))) / float(roi[2] * roi[3])
    print(f"Calibration blocks cover {cover * 100:.0f}% of the workspace box.")
    if cover < 0.35:
        print("Warning: blocks were too close together. Anything outside their area gets refused, or placed wrongly. "
              "Calibrate again with blocks in ALL corners of the picking area, including near the robot.")
    z_spread = np.ptp(np.array(points)[:, 2])
    if z_spread > 0.02:
        print(f"Warning: gripper height differed by {z_spread * 100:.0f} cm between blocks. Keep it level next time.")
    tcp = [float(v) for v in np.median(np.array(offsets), axis=0)]
    if np.ptp(np.array(offsets)[:, :3], axis=0).max() > 0.01:
        print("Warning: the TCP seems to have changed between blocks. Calibrate again with one fixed TCP.")
    print(f"TCP active during calibration (from the flange): z = {tcp[2]:.3f} m")
    save_json("hand_eye_calibration.json", {"T": T.tolist(), "block_center_z": zc, "intrinsics": list(K),
                                              "tcp_offset": tcp, "errors_mm": [float(v) for v in mm_err],
                                              "tilt_deg": [float(v) for v in tilts],
                                              "pixels": [list(map(float, p)) for p in pixels], "points": points,
                                              "mean_error_mm": float(np.mean(mm_err))})
    print("Saved hand_eye_calibration.json")
 
 
def cmd_check(args):
    """Report on the saved calibration and taught HOME pose, without moving anything."""
    path = "hand_eye_calibration.json"
    if not os.path.exists(path):
        die("check needs hand_eye_calibration.json, which 'calibrate' creates.")
    data = json.load(open(path))
    T, K = np.array(data["T"]), data["intrinsics"]
    pixels, points, zc = data["pixels"], data["points"], float(data["block_center_z"])
    print("Calibration residuals (saved calibration vs where you guided the gripper):")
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
        print("\nNo fingertip TCP was active, so the recorded positions are FLANGE positions. A gripper a few degrees "
              "off vertical then lands several cm from the block. Set the fingertip TCP on the pendant "
              "(Installation > TCP), then redo setup and calibrate.")
 
 
def cmd_setup(args):
    from rtde_receive import RTDEReceiveInterface
    if args.drops:                                   # re-teach the drop positions only
        if not os.path.exists(SETUP_FILE):
            die(f"'{SETUP_FILE}' is missing. Run setup without --drops first.")
        setup = json.load(open(SETUP_FILE))
        setup.setdefault("place", {})
    elif TOOL == "soft":                             # reuse the workspace box already set for the camera
        if not os.path.exists(ROI_FILE):
            die("Run  ./run_sorting.sh setup  with the RG2 first, it sets the workspace box.")
    else:
        cam = Camera()
        image, _, _ = cam.grab()
        cam.close()
        get_roi(image, reselect=True)
        print(f"Saved the workspace to {ROI_FILE}.\n")
    recv = RTDEReceiveInterface(args.ip)
    print("Use Free Drive on the pendant (Local mode) to teach. Keep the gripper pointing down.")
    if not args.drops:
        input("1) HOME: high above the table, out of the camera's view of the blocks. Press Enter to save...")
        pose, q = list(recv.getActualTCPPose()), list(recv.getActualQ())
        if tool_down(pose[3:]) < 0.95:
            die("Gripper is not pointing straight down at HOME. Teach it again.")
        setup = {"home_pose": pose, "home_q": q, "place": {}, "tool": TOOL}
    try:
        centre_z = float(json.load(open("hand_eye_calibration.json"))["block_center_z"])
    except (OSError, KeyError, ValueError):
        centre_z = None
    table_cal = None if centre_z is None else centre_z - BLOCK_SIZE / 2   # flange height with the RG2 tips on the table
    if TOOL == "soft" and not args.drops:
        if table_cal is None:
            die("Soft gripper setup needs hand_eye_calibration.json (calibrated with the RG2).")
        while True:
            input("2) TABLE: lower the OPEN soft gripper straight down until the fingertips just touch the table "
                  "(anywhere in the workspace). Press Enter to save...")
            off = float(recv.getActualTCPPose()[2]) - table_cal
            if abs(off) < 0.25:
                break
            print(f"   That is {off * 100:.0f} cm away from the RG2 table level. Are the fingertips touching the table?")
        setup["tool_z_offset"] = off
        print(f"   Soft gripper reaches {abs(off) * 100:.1f} cm {'less far' if off > 0 else 'further'} than the RG2.")
    for color in (COLORS if ENABLE_CUBES else ()):
        while True:
            input(f"2) DROP point for {color.upper()} blocks: lower the gripper to the release point "
                  f"(outside the workspace box, 0.3-0.65 m from the base). Press Enter to save...")
            p = [float(v) for v in recv.getActualTCPPose()[:3]]
            warning = drop_reach_warning(p)
            if not warning:
                break
            print(f"   {color.upper()} at x={p[0]:.3f} y={p[1]:.3f} z={p[2]:.3f}: {warning}")
        print(f"   Saved {color.upper()}: x={p[0]:.3f} y={p[1]:.3f} z={p[2]:.3f} "
              f"({math.hypot(p[0], p[1]):.2f} m from the base)")
        setup["place"][color] = p
    if ENABLE_CAN:
        if table_cal is None:
            die("Run calibrate first, teaching the can needs hand_eye_calibration.json.")
        how = ("lower the OPEN soft gripper over it until the fingers surround the top of the can, where they "
               "should grip" if TOOL == "soft" else
               "lower the OPEN gripper around it to where it should grip (about 3-4 cm below the top, gripper body "
               "clear of the lid)")
        top_ok = CAN_HEIGHT + 0.02 if TOOL == "soft" else CAN_HEIGHT - 0.01   # soft fingers wrap over the top
        while True:
            input(f"3) CAN GRIP: stand a can upright anywhere in the workspace and {how}. "
                  "Tip: close the gripper from the pendant toolbar to test the hold, open it again, then "
                  "press Enter to save...")
            g = [float(v) for v in recv.getActualTCPPose()[:3]]
            grip = g[2] - table_cal                                   # same table and TCP as calibration
            tip = grip - tool_offset(setup)
            if 0.03 < tip < top_ok:
                break
            print(f"   Fingertips are {tip * 100:.1f} cm above the table, but the can is only "
                  f"{CAN_HEIGHT * 100:.1f} cm tall. Lower the open gripper until the fingers are around the can "
                  f"(standing on the table).")
        setup["can_grip_height"] = grip
        print(f"   Saved can grip: fingertips {tip * 100:.1f} cm above the table.")
        while True:
            input("4) CAN DROP: move the gripper over the bin to where it should release the can "
                  "(can inside or just above the bin, clear of the walls). Press Enter to save...")
            p = [float(v) for v in recv.getActualTCPPose()[:3]]
            warning = drop_reach_warning(p, above=CAN_DROP_HOVER)
            if not warning and math.hypot(p[0], p[1]) < 0.25:
                warning = "too close to the robot base. Choose a spot further out."
            if not warning:
                break
            print(f"   CAN DROP at x={p[0]:.3f} y={p[1]:.3f} z={p[2]:.3f}: {warning}")
        setup["place"]["can"] = p
        setup["can_bin"] = True
        print(f"   Saved CAN DROP: x={p[0]:.3f} y={p[1]:.3f} z={p[2]:.3f} ({math.hypot(p[0], p[1]):.2f} m from the base)")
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
        die("Couldn't measure the table height. Set TABLE_Z_OVERRIDE.")
    print(f"Table height (robot frame): {table_z:.3f} m, confidence {conf:.0%}. Press Q to quit, S to print positions.")
    while True:
        image, depth, K = cam.grab(1)
        blocks = locate(image, depth, K, T, roi, table_z, setup, height_check)
        cv2.imshow(WIN, draw(image, blocks, banner=f"table z={table_z:.3f} m"))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            for b in blocks:
                print(f"{b['color']:6s} x={b['xyz'][0]:.3f} y={b['xyz'][1]:.3f} z={b['xyz'][2]:.3f}  {b['note']}")
            for p, why in getattr(locate, "dropped", []):
                print(f"(ignored tall object at x={p[0]:.3f} y={p[1]:.3f}: {why})")
            print()
        elif key == ord("q"):
            break
    cam.close()
    cv2.destroyAllWindows()
 
 
def cmd_gripper(args):
    robot = Robot(args.ip, control=False)
    names = (OPEN_PROGRAM, CLOSE_PROGRAM, OPEN_PROGRAM) if ENABLE_CUBES else ()
    if ENABLE_CAN:
        names += (CAN_OPEN_PROGRAM, CAN_CLOSE_PROGRAM, CAN_OPEN_PROGRAM)
    for name in names:
        print("Running program", name)
        t0 = time.time()
        robot.dash.run_program(name, CAN_GRIPPER_SECONDS if name in (CAN_OPEN_PROGRAM, CAN_CLOSE_PROGRAM) else None)
        print(f"   done in {time.time() - t0:.1f} s")
        time.sleep(1)
    robot.close()
 
 
def cmd_conveyor(args):
    robot = Robot(args.ip, control=False)
    try:
        print(f"Testing conveyor: DO{CONVEYOR_OUTPUT} on for {CONVEYOR_SECONDS:.0f} s...")
        robot.start_conveyor()
        time.sleep(CONVEYOR_SECONDS + 0.5)
        print("Finished, output is off.")
    finally:
        robot.close()
 
 
def ask(view, auto):
    cv2.imshow(WIN, view)
    if auto:
        key = cv2.waitKey(2000) & 0xFF
        return "quit" if key == ord("q") else "skip" if key == ord("n") else "go"
    print("   Enter/Space = pick, N = skip, Q = quit  (click the image window first)")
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
        die(f"HOME in {SETUP_FILE} isn't pointing down, run setup again.")
    setup_tcp = tcp_offset_from(setup["home_pose"], setup["home_q"])
    if TCP_OFFSET is not None:
        tcp = TCP_OFFSET
    else:
        tcp = setup_tcp if TOOL == "soft" else (cal_tcp or setup_tcp)   # each tool uses the TCP it was taught with
        if TOOL != "soft" and cal_tcp is not None and max(abs(a - b) for a, b in zip(cal_tcp[:3], setup_tcp[:3])) > 0.01:
            die(f"'setup' and 'calibrate' used different TCPs "
                f"(z = {setup_tcp[2]:.3f} m vs {cal_tcp[2]:.3f} m). Redo both with the same TCP active.")
    if math.hypot(*tcp[:3]) > 0.4:
        die(f"TCP offset {np.round(tcp[:3], 3).tolist()} doesn't look right, run setup again.")
    print(f"TCP for all moves (from the flange, m): x={tcp[0]:.3f} y={tcp[1]:.3f} z={tcp[2]:.3f}")
    flange_mode = math.hypot(*tcp[:3]) < 0.05
    if flange_mode:
        print("Note: the poses were taught with the TCP at the flange. It works because it is consistent,\n"
              "      but all values, heights included, refer to the flange and not the fingertips.\n"
              "      The depth height check is off in this mode.")
    cam = Camera()                                     # camera first, so a camera failure never touches the robot
    image, _, _ = cam.grab()
    roi = get_roi(image)
    robot = None
    try:
        robot = Robot(args.ip, tcp=tcp, check_tcp=not args.no_tcp_check)
        open(LOCK_FILE, "w").close()
        fix_owner(LOCK_FILE)
        robot.check_drops(setup)                     # report bad drop positions before anything moves
        if CONVEYOR_ENABLED and ENABLE_CUBES and not args.hover:
            robot._belt(False)                       # start with the belt off
        if not args.hover:
            print("Opening gripper...")
            robot.gripper(OPEN_PROGRAM if ENABLE_CUBES else CAN_OPEN_PROGRAM)
        if max(abs(a - b) for a, b in zip(robot.q(), setup["home_q"])) > 0.05:
            input("Robot will move to HOME. Keep the e-stop within reach and press Enter...")
            robot.movej(setup["home_q"])
        time.sleep(1.0)
        names = (list(COLORS) if ENABLE_CUBES else []) + (["can"] if ENABLE_CAN else [])
        table_z, placed, fails, skipped, last = None, {c: 0 for c in names}, {}, [], None
        shown_ignored = False
        while True:
            image, depth, K = cam.grab(6)
            if table_z is None:
                table_z, conf = estimate_table_z(depth, K, T, roi, known_z)
                if table_z is None or conf < 0.2:
                    raise RuntimeError("Table height reading is not reliable. Set TABLE_Z_OVERRIDE.")
                if flange_mode and known_z is not None:
                    print(f"Grip height from calibration (flange): {known_z + BLOCK_SIZE / 2:.3f} m")
                else:
                    print(f"Table height (robot frame): {table_z:.3f} m, confidence {conf:.0%}")
            blocks = locate(image, depth, K, T, roi, table_z, setup, not flange_mode)
            if locate.ignored and not shown_ignored:
                print(f"Skipping {locate.ignored} block(s) within {PLACE_ZONE_RADIUS * 100:.0f} cm of a drop position.")
                shown_ignored = True
            if last is not None:                      # did the last pick work?
                tol = CAN_SAME_SPOT if last["color"] == "can" else 0.025
                if any(b["color"] == last["color"] and np.linalg.norm(b["xyz"][:2] - last["xyz"][:2]) < tol
                       for b in blocks):
                    key = (last["color"], round(last["xyz"][0] / 0.03), round(last["xyz"][1] / 0.03))
                    fails[key] = fails.get(key, 0) + 1
                    placed[last["color"]] -= 1
                    print(f"   Pick failed, the {last['color']} {'can' if last['color'] == 'can' else 'block'} has not moved.")
                    if fails[key] >= 2:
                        skipped.append(last["xyz"][:2])
                last = None
            for b in blocks:
                tol = CAN_SAME_SPOT if b["color"] == "can" else 0.025
                if b["ok"] and any(np.linalg.norm(b["xyz"][:2] - s) < tol for s in skipped):
                    b["ok"], b["note"] = False, "skipped"
            if not blocks:
                print("Workspace is empty.")
                break
            candidates = [b for b in blocks if b["ok"]]
            if not candidates:
                print("Some blocks are left but none can be picked:")
                for b in blocks:
                    print(f"  {b['color']} at {b['xyz'][0]:.3f},{b['xyz'][1]:.3f}: {b['note']}")
                break
            pool = [b for b in candidates if b["color"] == "can"] or candidates   # cans first: they are the tallest obstacle
            roomy = [b for b in pool if not b["tight"]]                         # and can hide cubes behind them
            chosen = max(roomy or pool, key=lambda b: b["clear"])
            if not roomy:
                print("   Only tightly packed blocks left, not much room for the fingers.")
            x, y, z = chosen["xyz"]
            print(f"Next: {chosen['color']} {'' if chosen['color'] == 'can' else 'block '}at x={x:.3f} y={y:.3f} z={z:.3f}")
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
        print("Finished. Placed:", ", ".join(f"{c}={n}" for c, n in placed.items()))
        if robot.ctrl is not None and max(abs(a - b) for a, b in zip(robot.q(), setup["home_q"])) > 0.05:
            robot.movej(setup["home_q"])
        if os.path.exists(LOCK_FILE):
            os.remove(LOCK_FILE)
    except KeyboardInterrupt:
        print("\nStopped by the user.")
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
    parser.add_argument("command", choices=["calibrate", "check", "setup", "detect", "gripper", "conveyor", "run"])
    parser.add_argument("--ip", default=ROBOT_IP)
    parser.add_argument("--auto", action="store_true", help="run: pick without asking each time")
    parser.add_argument("--no-tcp-check", action="store_true", help="run: skip the TCP check on the robot")
    parser.add_argument("--hover", action="store_true", help="run: hover over each block without gripping")
    parser.add_argument("--reselect", action="store_true", help="detect: redraw the workspace box")
    parser.add_argument("--drops", action="store_true", help="setup: teach only the drop positions again")
    parser.add_argument("--cubes", action="store_true", help="sort the cubes (RG2)")
    parser.add_argument("--cans", action="store_true", help="sort the cans")
    parser.add_argument("--tool", choices=sorted(TOOLS), default="rg2", help="gripper fitted (default rg2)")
    args = parser.parse_args()
    if args.command != "calibrate" and args.command != "check":
        configure(args)
    elif args.tool != "rg2":
        die("Fit the RG2 to calibrate or check.")
    code = 0
    try:
        {"calibrate": cmd_calibrate, "check": cmd_check, "setup": cmd_setup, "detect": cmd_detect, "gripper": cmd_gripper,
         "conveyor": cmd_conveyor, "run": cmd_run}[args.command](args)
    except KeyboardInterrupt:
        code = 130
    except Exception as err:                                           # noqa: BLE001
        print(f"\nERROR: {err}")
        code = 1
    sys.stdout.flush()
    os._exit(code)
 
 
if __name__ == "__main__":
    main()
