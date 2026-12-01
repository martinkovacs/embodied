# The lab UI (:8082): setup, calibration, detection, 3D, the arm by hand, and Auto sort.  ./lab.sh python robot_app.py
import argparse
import asyncio
import json
import os
import threading
import time
from concurrent.futures import Future, InvalidStateError
from math import cos, sin

import cv2
import numpy as np
from fastapi.responses import Response
from nicegui import app, run, ui

import calib_app as ca
import pieces
import robot_frame      # first: puts ros_ws/src/arm_node on sys.path
import auto_sort
from arm_node.kinematics import (FOREARM, GRASP_Z, HOME, J1_X, J2_Z, LIFT, PLACE_RISE, PLACE_Z, R_MIN, SHOW, TOOL,  # noqa: E402
                                 UP_X, UP_Z, TILTS, check_rest, fk, jog, max_r, rest_moves, rise, straight_down,
                                 travel_moves, vertical, wake_moves)
from calib_app import SIDES, Engine
from cameras import ROOT

PORT = 8082
OPEN, CLOSED, GRIP_PIECE = 0.019, -0.01, -0.008    # as in arm_node.py
EMPTY_MARGIN = 0.001                    # as in arm_node.py
MAX_SPEED, AIR_SPEED, AIR_MM = 0.6, 0.25, 40.0
TORQUE_SERVICE = "/dynamixel_hardware_interface/set_dxl_torque"
TIMEOUT_S = {"wake": 150.0, "torque_on": 160.0, "rest": 120.0}  # a joint-by-joint wake is slow; every other
CMD_TIMEOUT_S = 60.0                    # (runner.py's ARM_TIMEOUT_S)
STOP_CONFIRM_S = 8.0                    # arm_node's worst case to confirm a stop (runner.py's STOP_CONFIRM_S)
JOINT_STALE_S = 1.0
SNAP_MM = 25.0                          # a click this close to a detected piece means that piece
SPACING_MM = 40.0                       # runner.py's: room for the open fingers between pieces
MOVES = ("home", "show", "pick", "place", "wake")   # what "air" slows down (hover and jog are always slow)
DRAG_MM = 25.0                          # a press and release this far apart on a zone moves it
JOG_STEP = 0.1                          # rad per key press (arm_node allows up to kinematics.JOG_MAX)
JOG_KEYS = {"1": (1, 1), "q": (1, -1), "2": (2, 1), "w": (2, -1), "3": (3, 1), "e": (3, -1), "4": (4, 1), "r": (4, -1)}
LOG = ROOT / "logs" / "robot_app.log"


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    try:
        LOG.parent.mkdir(exist_ok=True)
        with LOG.open("a") as f:
            f.write(f"{time.strftime('%Y-%m-%d')} {line}\n")
    except OSError:
        pass


# ---------------------------------------------------------------- the arm's two stand-ins

class RosLink:
    real = True

    def __init__(self, host):
        self.host = host
        self.label = f"rosbridge {host}:9090"
        self.lock = threading.Lock()
        self.ros = None
        self.q, self.grip, self.q_at = None, None, 0.0
        self.waiting: dict[str, Future] = {}
        self.n, self.nonce = 0, os.urandom(3).hex()     # an answer meant for another program never matches ours
        self.epoch = 0

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    @property
    def connected(self):
        return bool(self.ros and self.ros.is_connected)

    def _run(self):
        import roslibpy
        self.rl = roslibpy
        ros = roslibpy.Ros(host=self.host, port=9090)
        ros.factory.set_max_delay(3.0)
        self.cmd = roslibpy.Topic(ros, "/arm/cmd", "std_msgs/String")
        self.cmd.advertise()            # now: the first message on a fresh topic can go missing
        roslibpy.Topic(ros, "/arm/status", "std_msgs/String").subscribe(self._on_status)
        roslibpy.Topic(ros, "/joint_states", "sensor_msgs/JointState", throttle_rate=50).subscribe(self._on_joints)
        self.ros = ros
        try:
            ros.run(timeout=2)
        except Exception:
            pass                        # not up yet: the factory keeps trying
        was = False
        while True:
            now = ros.is_connected
            if now and not was:
                self.epoch += 1
            if was and not now:
                self._fail_all("the connection to rosbridge dropped")
            was = now
            time.sleep(0.2)

    def _on_joints(self, m):
        pos = dict(zip(m["name"], m["position"]))
        if not any(j in pos for j in robot_frame.JOINTS):
            return
        with self.lock:
            if all(j in pos and np.isfinite(pos[j]) for j in robot_frame.JOINTS):
                self.q, self.q_at = [float(pos[j]) for j in robot_frame.JOINTS], time.monotonic()
            else:
                self.q = None           # fail closed, as arm_node does
            if "gripper_left_joint" in pos:
                self.grip = float(pos["gripper_left_joint"])

    def _on_status(self, m):            # roslibpy's thread
        try:
            s = json.loads(m["data"])
        except (ValueError, TypeError):
            return
        if s.get("state") == "started":
            return
        with self.lock:
            fut = self.waiting.pop(s.get("id"), None)
        if fut is not None:
            try:
                fut.set_result(s)
            except InvalidStateError:   # timed out meanwhile: nobody waits for it any more
                pass

    def _fail_all(self, reason):
        with self.lock:
            futs, self.waiting = list(self.waiting.values()), {}
        for f in futs:
            try:
                f.set_result({"state": "failed", "reason": reason})
            except InvalidStateError:
                pass

    def state(self):
        with self.lock:
            return self.q, self.grip, time.monotonic() - self.q_at

    def send(self, cmd):
        fut = Future()
        if not self.connected:          # roslibpy would queue it and send it on reconnect: a stale command
            fut.set_result({"state": "failed", "reason": "no connection to rosbridge: is ./lab.sh arm running?"})
            return fut
        with self.lock:
            self.n += 1
            cid = f"{self.nonce}-{self.n}"
            self.waiting[cid] = fut
        self.cmd.publish(self.rl.Message({"data": json.dumps({"id": cid} | cmd)}))
        return fut

    def torque_off(self):
        if not self.connected:
            raise RuntimeError("no connection to rosbridge")
        svc = self.rl.Service(self.ros, TORQUE_SERVICE, "std_srvs/SetBool")
        res = svc.call(self.rl.ServiceRequest({"data": False}), timeout=5)
        if not res.get("success", False):
            raise RuntimeError(res.get("message") or "the arm's driver refused")
        return res.get("message", "")


class SimLink:
    real = False
    label = "simulated arm (--fake-arm)"
    connected = True
    epoch = 1

    def __init__(self):
        self.lock = threading.Lock()
        self.q, self.grip = list(HOME), OPEN
        self.busy, self.stopping = False, threading.Event()
        self.table_z, self.op_xy, self.table_known = 0.0, None, False    # as arm_node

    def start(self):
        pass

    def state(self):
        with self.lock:
            return list(self.q), self.grip, 0.0

    def send(self, cmd):
        fut = Future()
        if cmd["op"] == "stop":
            self.stopping.set()
            threading.Thread(target=self._confirm_stop, args=(fut,), daemon=True).start()
            return fut
        with self.lock:
            if self.busy:
                fut.set_result({"state": "failed", "reason": "busy"})
                return fut
            self.busy = True
            self.stopping.clear()
        threading.Thread(target=self._run, args=(cmd, fut), daemon=True).start()
        return fut

    def torque_off(self):
        return "simulated: nothing to let go"

    def _confirm_stop(self, fut):
        end = time.monotonic() + 2
        while self.busy and time.monotonic() < end:
            time.sleep(0.02)
        fut.set_result({"state": "done"} if not self.busy else {"state": "failed", "reason": "stop: still moving"})

    def _run(self, cmd, fut):
        try:
            self._do(cmd)
            res = {"state": "done"}
        except Exception as e:
            res = {"state": "failed", "reason": str(e)}
        with self.lock:
            self.busy = False
        try:
            fut.set_result(res)
        except InvalidStateError:       # cancelled by a STOP meanwhile
            pass

    def _do(self, cmd):
        op, air = cmd["op"], bool(cmd.get("air"))
        speed = AIR_SPEED if air or op in ("hover", "wake", "jog") else MAX_SPEED
        q = list(self.q)
        if op == "open":
            return self._grip(OPEN)
        if op == "close":
            return self._grip(CLOSED)
        if op == "jog":
            return self._moves([[jog(q, int(cmd["joint"]), float(cmd["delta"]), self.table_z)]], speed)
        if op in ("home", "show"):
            return self._moves(travel_moves(q, HOME if op == "home" else SHOW, self.table_z, self.op_xy), speed)
        if op in ("wake", "torque_on"):     # the simulated arm never lets go: torque_on is just its wake
            return self._moves(wake_moves(q, self.table_z, self.op_xy), AIR_SPEED)
        if op == "rest":                    # and rest just lays it down
            return self._moves(rest_moves(q, cmd["q"], self.table_z, self.op_xy), AIR_SPEED)
        x, y, z = float(cmd["x"]), float(cmd["y"]), float(cmd["z"])
        if op == "hover":
            target = vertical(x, y, z + GRASP_Z + LIFT, z + GRASP_Z)[0]
            visit = max(self.table_z, z) if self.table_known else z
            self.table_z, self.table_known = z, True
            return self._moves(travel_moves(q, target, visit, self.op_xy), speed)
        if op not in ("pick", "place"):
            raise ValueError(f"unknown op {op!r}")
        up = z + GRASP_Z + LIFT
        down = z + (GRASP_Z if op == "pick" else PLACE_Z) + (AIR_MM if air else 0)
        descent, ascent = vertical(x, y, up, down), vertical(x, y, down, up)
        visit = max(self.table_z, z) if self.table_known else z
        self.op_xy, self.table_z, self.table_known = (x, y), z, True
        self._moves(travel_moves(q, descent[0], visit, self.op_xy), speed)
        if op == "pick":
            self._grip(OPEN)
        self._moves([descent], speed)
        self._grip(OPEN if op == "place" else GRIP_PIECE + (0 if air else 0.002))   # a piece stops the fingers short
        self._moves([ascent], speed)
        if op == "place":                  # as arm_node: higher before swinging away
            extra = rise(x, y, ascent[-1], up, up + PLACE_RISE)
            if extra:
                self._moves([extra], speed)
        self.op_xy = None

    def _moves(self, moves, speed):
        for points in moves:
            for target in points:
                start = list(self.q)
                dur = max(max(abs(a - b) for a, b in zip(start, target)) / speed, 0.05)
                t0 = time.monotonic()
                while True:
                    if self.stopping.is_set():
                        raise RuntimeError("stopped")
                    f = min(1.0, (time.monotonic() - t0) / dur)
                    with self.lock:
                        self.q = [a + (b - a) * f for a, b in zip(start, target)]
                    if f >= 1:
                        break
                    time.sleep(0.03)

    def _grip(self, pos):
        g0, t0 = self.grip, time.monotonic()
        while (f := min(1.0, (time.monotonic() - t0) / 0.6)) < 1:
            if self.stopping.is_set():
                raise RuntimeError("stopped")
            with self.lock:
                self.grip = g0 + (pos - g0) * f
            time.sleep(0.03)
        with self.lock:
            self.grip = pos


# ---------------------------------------------------------------- robot state and commands

def arm_points(q):
    q1, q2, q3, q4 = q
    r2, z2 = UP_X * cos(q2) + UP_Z * sin(q2), J2_Z - UP_X * sin(q2) + UP_Z * cos(q2)
    a = q2 + q3
    r3, z3 = r2 + FOREARM * cos(a), z2 - FOREARM * sin(a)
    b = a + q4
    r4, z4 = r3 + TOOL * cos(b), z3 - TOOL * sin(b)
    return np.array([(J1_X + r * cos(q1), r * sin(q1), z) for r, z in ((0, 0), (0, J2_Z), (r2, z2), (r3, z3), (r4, z4))])


class Robot:
    def __init__(self, E: Engine, link):
        self.E, self.link = E, link
        self.path = E.data / "robot_frame.json"     # --files: development data, never the lab's fit
        self.T = None
        self.load_frame()
        self.air = True
        self.busy = None                # the running command, described
        self.last = "no command sent yet"
        self.torque_off = False         # set by Torque off, cleared when the ROS side restarts
        self.epoch = link.epoch
        self.target = None              # {"kind": "piece" | "spot", "x", "y", "color"}
        self.holding = None
        self.points = []                # fit: [(table xyz, fingertip robot xyz)]
        self.rest_path = E.data / "rest_pose.json"
        self.rest = None                # the saved rest pose [q1..q4], or None
        try:
            self.rest = check_rest(json.loads(self.rest_path.read_text())["q"])
        except FileNotFoundError:
            pass
        except Exception as e:          # a broken file: no rest pose rather than a wrong one
            log(f"ignoring {self.rest_path}: {e}")

    def save_rest(self):
        q, _ = self.joints()
        if q is None:
            raise ValueError("no fresh /joint_states from the arm")
        rest = [round(v, 3) for v in check_rest(q)]
        self.rest_path.parent.mkdir(parents=True, exist_ok=True)
        self.rest_path.write_text(json.dumps({"q": rest}, indent=2))
        self.rest = rest
        return rest

    def load_frame(self):
        path = self.path
        if not path.exists() and self.E.files:
            path = ROOT / "synthetic" / "robot_frame.json"  # the synthetic scene's fit
        self.T = robot_frame.load(path) if path.exists() else None

    def poll(self):
        if self.link.epoch != self.epoch:   # the ROS side (re)started: torque is on again
            self.epoch, self.torque_off = self.link.epoch, False

    # -- positions
    def joints(self):
        q, grip, age = self.link.state()
        return (q, grip) if q is not None and age < JOINT_STALE_S else (None, grip)

    def tip(self):
        q, _ = self.joints()
        return None if q is None else np.array(fk(q))

    def to_robot(self, x, y):
        return robot_frame.to_robot(self.T, (x, y, 0.0))    # z: the table surface there, as runner.py

    def to_table(self, p):
        Ti = np.linalg.inv(self.T)
        return np.asarray(p, float) @ Ti[:3, :3].T + Ti[:3, 3]

    def reach(self, x, y):
        if self.T is None:
            return "no table → robot fit yet (Table → robot fit below)"
        rx, ry, rz = self.to_robot(x, y)
        try:
            vertical(rx, ry, rz + GRASP_Z + LIFT, rz + GRASP_Z)
        except ValueError as e:
            return str(e)
        return None

    # -- commands
    @property
    def can_move(self):
        return self.link.connected and not self.busy and not self.torque_off

    async def do(self, op, xy=None, **fields):
        if self.busy:
            raise RuntimeError(f"still running: {self.busy}")
        if self.torque_off and op not in ("torque_on", "stop"):
            raise RuntimeError("torque is off: Torque on & home first (or restart ./lab.sh arm)")
        cmd, what = {"op": op, **fields}, " ".join([op, *(f"{k} {v}" for k, v in fields.items())])
        if xy is not None:
            if self.T is None:
                raise RuntimeError("no table → robot fit yet")
            rx, ry, rz = self.to_robot(*xy)
            cmd |= {"x": round(float(rx), 1), "y": round(float(ry), 1), "z": round(float(rz), 1)}
            what = f"{op} at table ({xy[0]:.0f}, {xy[1]:.0f})"
        if self.air and op in MOVES:
            cmd["air"] = True
            what += " (air)"
        self.busy, self.last = what, f"{what}: running"
        log(f"send {what}: {json.dumps(cmd)}")
        timeout = TIMEOUT_S.get(op, CMD_TIMEOUT_S)
        try:
            s = await asyncio.wait_for(asyncio.wrap_future(self.link.send(cmd)), timeout)
        except TimeoutError:
            ok, why = await self.stop()     # a hung command: the arm may still be moving
            self.last = (f"{what}: no answer in {timeout:.0f} s. Stop " +
                         ("confirmed" if ok else f"NOT confirmed ({why}): use the power switch"))
            raise RuntimeError(self.last) from None
        finally:
            self.busy = None
        if s.get("state") != "done":
            self.last = f"{what}: failed: {s.get('reason', s.get('state'))}"
            raise RuntimeError(s.get("reason", s.get("state")))
        self.last = f"{what}: done"
        if op == "torque_on":
            self.torque_off = False     # only on success: a failed one may have left torque either way
        elif op == "rest" and fields.get("torque_off") and self.link.real:
            self.torque_off = True

    async def stop(self):
        try:
            s = await asyncio.wait_for(asyncio.wrap_future(self.link.send({"op": "stop"})), STOP_CONFIRM_S)
        except TimeoutError:
            return False, f"no answer from arm_node in {STOP_CONFIRM_S:.0f} s"
        return (True, None) if s.get("state") == "done" else (False, s.get("reason", s.get("state")))

    # -- table -> robot fit
    def add_point(self, x, y):
        tip = self.tip()
        if tip is None:
            raise ValueError("no fresh /joint_states from the arm")
        self.points.append(((float(x), float(y), 0.0), tuple(float(v) for v in tip)))

    def fit(self):
        if not self.points:
            return None, None, None, None
        table, robot = (np.array(v) for v in zip(*self.points))
        saved = (np.linalg.norm(robot_frame.to_robot(self.T, table) - robot, axis=1)
                 if self.T is not None else None)
        if len(self.points) < 4:
            return saved, None, None, f"{4 - len(self.points)} more point(s) for a new fit"
        sv = np.linalg.svd(table[:, :2] - table[:, :2].mean(0), compute_uv=False) / np.sqrt(len(table))
        if sv[1] < 15 or sv[1] < 0.15 * sv[0]:
            return saved, None, None, "the points lie almost on a line: add some spread over the work area"
        T = robot_frame.kabsch(table, robot)
        err = np.linalg.norm(robot_frame.to_robot(T, table) - robot, axis=1)
        if T[2, 2] < 0:
            return saved, None, None, "the fit turns the table upside down: the typed points are mirrored (wrong sign of y?)"
        return saved, T, err, None

    def save_fit(self):
        _, T, _, problem = self.fit()
        if T is None:
            raise ValueError(problem or "no fit")
        table, robot = (np.array(v) for v in zip(*self.points))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"T_robot_table": T.tolist(), "table": table.tolist(), "robot": robot.tolist()},
                                        indent=2))
        self.T = T
        return T


# ---------------------------------------------------------------- picture geometry

def ray_to_plane(view, u, v, z):
    ray = cv2.undistortPoints(np.array([[[u, v]]], np.float32), view.K, view.dist).reshape(2)
    d = view.T[:3, :3].T @ np.array([ray[0], ray[1], 1.0])
    c = view.cam_c
    return tuple((c + (z - c[2]) / d[2] * d)[:2])


def click_to_table(view, kind, u, v):
    if kind == "top":
        top = view.view_to_table(u, v)
        u, v = view.project([[top[0], top[1], view.z]])[0]
    else:
        top = view.view_to_table(*view.image_to_view(u, v))
    return top, ray_to_plane(view, u, v, 0.0)


def to_px(view, kind, xyz):
    u, v = view.project([xyz])[0]
    return view.image_to_view(u, v) if kind == "top" else (u, v)


# ---------------------------------------------------------------- UI

def make_auto(E: Engine, R: Robot):
    async def see():
        fid, t0 = E.frame_id, time.monotonic()
        while True:
            d = E.det
            if d and (E.files or d["key"][0] > fid):
                found = [(p.color, float(st[0]), float(st[1])) for p, st in d["matched"] if st is not None]
                others = [(float(p.table_mm[0]), float(p.table_mm[1])) for side in d["lone"] for p in side
                          if p.table_mm is not None]
                return found, others
            if time.monotonic() - t0 > auto_sort.DETECT_TIMEOUT_S:
                raise RuntimeError(f"no fresh detection in {auto_sort.DETECT_TIMEOUT_S:.0f} s"
                                   + (f": {E.det_error}" if E.det_error else ": cameras on and calibrated?"))
            await asyncio.sleep(0.1)

    def spot_ok(x, y):
        views = E.views
        if not views or not all(ca.seen_by(v, (x, y, v.z)) for v in views):
            return False
        rx, ry, rz = R.to_robot(x, y)
        try:                            # placed straight down: a tilted descent can clip the piece next to it
            straight_down(rx, ry, rz + GRASP_Z + LIFT, rz + PLACE_Z)
            return True
        except ValueError:
            return False

    def gripped():                      # after the pick and home: fingers fully closed = nothing in them
        grip = R.joints()[1]
        return grip is None or grip > GRIP_PIECE + EMPTY_MARGIN
    path = E.data / "zones.json"
    try:
        zones = auto_sort.load_zones(path)
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
        log(f"ignoring {path}: {e}")
        zones = None
    A = auto_sort.Auto(R, see, spot_ok, zones=zones, gripped=gripped)
    A.zones_path = path
    return A


def build_ui(E: Engine, R: Robot, A: auto_sort.Auto):
    @app.get("/v2img/{name}.jpg")
    def image(name: str, mask: str = "", misses: int = 0, lone: int = 0):    # as calib_app.build_ui's
        try:
            img = ca.picture(E, name, mask or None, bool(misses), bool(lone))
        except Exception as e:
            img = ca.placeholder(f"error: {e}"[:60])
        if img is None:
            img = ca.placeholder("no picture yet")
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @ui.page("/")
    def page():
        ui.page_title("Calibration + robot")
        ui.query("body").style("background: #121212")

        with ui.header().classes("items-center bg-slate-800 gap-3"):
            ui.label("Calibration + robot").classes("text-lg font-medium")
            if E.files:
                ui.button(icon="chevron_left", on_click=lambda: E.step(-1)).props("flat dense color=white")
                ui.button(icon="chevron_right", on_click=lambda: E.step(1)).props("flat dense color=white")
            src = ui.label().classes("text-sm opacity-80")
            ui.space()
            chip_cam = ui.chip(icon="videocam").props("dense")
            chip_cal = ui.chip(icon="straighten").props("dense")
            chip_det = ui.chip(icon="category").props("dense")
            chip_arm = ui.chip(icon="precision_manufacturing").props("dense")

        with ui.tabs().classes("w-full") as tabs:
            t_setup = ui.tab("Setup", icon="settings")
            t_cal = ui.tab("Calibration", icon="grid_on")
            t_det = ui.tab("Detection", icon="center_focus_weak")
            t_3d = ui.tab("3D", icon="view_in_ar")
            t_rob = ui.tab("Robot", icon="precision_manufacturing")
            t_auto = ui.tab("Auto", icon="smart_toy")

        with ui.tab_panels(tabs, value=t_setup if E.cams is None else t_cal).classes("w-full bg-transparent"):
            with ui.tab_panel(t_setup):
                ca.setup_panel(E, tabs, t_cal)
            with ui.tab_panel(t_cal).classes("p-2"):
                cal = ca.calibration_panel(E)
            with ui.tab_panel(t_det).classes("p-2"):
                det = ca.detection_panel(E)
            with ui.tab_panel(t_3d).classes("p-2"):
                with ui.column().classes("w-full gap-0") as box:
                    d3 = ca.scene_panel(E)
                arm3d = Arm3D(next(e for e in box.descendants() if isinstance(e, ui.scene)), R)
            with ui.tab_panel(t_rob).classes("p-2"):
                rob = robot_panel(E, R, A)
            with ui.tab_panel(t_auto).classes("p-2"):
                auto = auto_panel(E, R, A)

        def tick():
            tab = tabs.value if isinstance(tabs.value, str) else tabs.value.props["name"]
            R.poll()
            src.text = E.source_label()
            if E.cam_error:
                chip_cam.text, color = E.cam_error, "negative"
            elif E.cams:
                chip_cam.text, color = "cameras on", "positive"
            else:
                chip_cam.text, color = "no cameras", "grey"
            chip_cam.props(f"color={color} text-color=white")
            chip_cal.text, color = E.calib_status()
            chip_cal.props(f"color={color} text-color=white")
            d = E.det
            if E.det_error:
                chip_det.text, color = E.det_error[:50], "negative"
            elif d:
                n = sum(st is not None for _, st in d["matched"])
                chip_det.text, color = f"{n} piece{'s' if n != 1 else ''} · {d['seconds']:.1f} s", "positive"
            else:
                chip_det.text, color = "detection off", "grey"
            chip_det.props(f"color={color} text-color=white")
            chip_arm.text, color = arm_chip(R)
            chip_arm.props(f"color={color} text-color=white")
            E.want_detect = A.running or (tab in (t_det.props["name"], t_3d.props["name"], t_rob.props["name"],
                                                  t_auto.props["name"]) and det.live.value)
            auto.dialog_tick()      # the question pops up whatever tab is open
            E.want_corners = tab == t_cal.props["name"]
            if tab == t_cal.props["name"]:
                cal.tick()
            elif tab == t_det.props["name"]:
                det.tick()
            elif tab == t_3d.props["name"]:
                d3.tick()
                arm3d.tick()
            elif tab == t_rob.props["name"]:
                rob.tick()
            elif tab == t_auto.props["name"]:
                auto.tick()
            if tab != t_rob.props["name"]:
                rob.kb.value = False    # the arm's keys only work where its state and STOP are on screen
        ui.timer(0.2, tick)


def arm_chip(R: Robot):
    if not R.link.connected:
        return "arm: not connected", "grey"
    if R.torque_off:
        return "arm: torque off", "warning"
    if R.busy:
        return f"arm: {R.busy}"[:50], "primary"
    if R.joints()[0] is None:
        return "arm: no joint states", "negative"
    return "arm: ready" + (" · air" if R.air else " · REAL moves"), "positive" if R.air else "deep-orange"


def robot_panel(E: Engine, R: Robot, A: auto_sort.Auto):
    with ui.row().classes("w-full no-wrap gap-3 items-start"):
        with ui.column().classes("flex-1 min-w-0 gap-2"):
            with ui.row().classes("w-full items-center gap-2"):
                kind = ui.toggle({"top": "Top view", "cam": "Camera"}, value="top").props("dense")
                side = ui.toggle({"left": "Left", "right": "Right"}, value="left").props("dense")
                show_zones = ui.switch("Reach + zones", value=True).props("dense")
                ui.space()
                hint = ui.label().classes("text-sm text-amber-300")
                ui.label("A click:").classes("text-sm")
                mode = ui.toggle({"move": "chooses a target", "fit": "names a board corner"}, value="move") \
                    .props("dense").tooltip("Move a piece, or Table → robot fit")
            img = ui.interactive_image(events=["mousedown", "mouseup", "click"], sanitize=False).classes("w-full cursor-crosshair")
            ui.label("Coloured circles: pieces both cameras see. Yellow: the chosen piece, cyan: the chosen spot, orange "
                     "ring: the fingertips (with their height over the table), white dots: the fit points. Grey dashed "
                     "rings: where the arm can pick and place (straight down near it, leaning out up to 30° further away); coloured outlines: the Auto "
                     "zones, with the spots it can use. Needs Live detection on (Detection tab).") \
                .classes("text-xs opacity-60")
        with ui.column().classes("w-[440px] shrink-0 gap-3"):
            with ui.card().classes("w-full gap-2"):
                ui.label("Arm").classes("text-base font-medium")
                status = ui.label().classes("text-sm whitespace-pre-line font-mono")
                with ui.column().classes("w-full gap-1") as torque_banner:
                    ui.label("Torque is off: the arm can be moved by hand. When done, let it rest (or hold it still) "
                             "and press Torque on & home: it holds where it lies, then rises slowly to home and can "
                             "sweep sideways, so no pieces near it. Or restart ./lab.sh arm.") \
                        .classes("text-sm text-amber-400")
                    b_torque_on = ui.button("Torque on & home", icon="power", on_click=lambda: cmd("torque_on")) \
                        .props("dense color=warning")
                with ui.row().classes("w-full items-center gap-2"):
                    air_sw = ui.switch("Air (dry run)").bind_value(R, "air").tooltip(
                        f"Every move slow; picks and places stop {AIR_MM:.0f} mm above the table, nothing is gripped")
                    air_note = ui.label().classes("text-sm")
                with ui.row().classes("gap-2"):
                    b_wake = ui.button("Wake", icon="north", on_click=lambda: cmd("wake")).props("dense").tooltip(
                        "Slowly up to home from wherever the arm lies. Can sweep sideways: clear table")
                    b_home = ui.button("Home", icon="home", on_click=lambda: cmd("home")).props("dense")
                    b_show = ui.button("Show", icon="front_hand", on_click=lambda: cmd("show")).props("dense") \
                        .tooltip("Hold the gripper out to the participant, as for a question")
                    b_open = ui.button("Open gripper", icon="open_in_full", on_click=lambda: cmd("open")).props("dense")
                    b_close = ui.button("Close gripper", icon="close_fullscreen", on_click=lambda: cmd("close")) \
                        .props("dense")
                with ui.row().classes("w-full items-center gap-2"):
                    b_save_rest = ui.button("Save as rest", icon="bookmark_add", on_click=lambda: save_rest()) \
                        .props("dense flat").tooltip("The arm's pose now becomes its rest pose. Works with torque "
                                                     "off: let the arm fold into its own rest, then save")
                    b_rest = ui.button("Go to rest", icon="airline_seat_flat", on_click=lambda: rest(False)) \
                        .props("dense").tooltip("Slowly home, then down to the rest pose. Can sweep the table "
                                                "around the arm: clear it")
                    b_rest_off = ui.button("Rest & torque off", icon="power_off", on_click=lambda: rest(True)) \
                        .props("dense color=warning").tooltip("Go to rest, then torque off: lying there, it has "
                                                              "nowhere to fall")
                rest_note = ui.label().classes("text-xs opacity-70 font-mono")
                b_stop = ui.button("STOP", icon="pan_tool", on_click=lambda: stop()) \
                    .props("color=negative size=lg").classes("w-full")
                with ui.row().classes("w-full items-center gap-2 no-wrap"):
                    kb = ui.switch("Keyboard").tooltip("Off by itself when you leave this tab")
                    ui.label(f"1/q 2/w 3/e 4/r: joint 1-4 ± {JOG_STEP:.2f} rad · o/p: open/close gripper · h: home · "
                             "Esc: STOP").classes("text-xs opacity-70")

            with ui.card().classes("w-full gap-2"):
                ui.label("Move a piece").classes("text-base font-medium")
                ui.label("Click a piece in the picture to hover over it or pick it up, then click a free spot to put it "
                         "there. Home afterwards.").classes("text-xs opacity-60")
                fit_mode_note = ui.label("A click now names a board corner for the fit: switch it to 'chooses a target' "
                                         "above the picture.").classes("text-sm text-amber-400")
                target = ui.label().classes("text-sm whitespace-pre-line")
                holding = ui.label().classes("text-sm")
                with ui.row().classes("gap-2"):
                    b_hover = ui.button("Hover", icon="vertical_align_bottom", on_click=lambda: move("hover")) \
                        .props("dense").tooltip("Fingertips stop above it (approach height), slowly")
                    b_pick = ui.button("Pick", icon="pan_tool_alt", on_click=lambda: move("pick")).props("dense")
                    b_place = ui.button("Place", icon="place_item", on_click=lambda: move("place")).props("dense")
                    ui.button(icon="close", on_click=lambda: setattr(R, "target", None)).props("flat dense") \
                        .tooltip("Forget the target")

            with ui.expansion("Zones (where Auto puts the pieces)", icon="dashboard_customize") \
                    .classes("w-full bg-zinc-900 rounded"):
                zones = zone_section(R, A)

            with ui.expansion("Table → robot fit", icon="architecture",
                              on_value_change=lambda e: mode.set_value("fit" if e.value else "move")) \
                    .classes("w-full bg-zinc-900 rounded"):
                fit = fit_section(E, R)

    async def cmd(op, xy=None):
        try:
            await R.do(op, xy)
            log(R.last)
            ui.notify(R.last, type="positive")
            return True
        except Exception as e:
            log(f"{op} FAILED: {e}")
            ui.notify(f"{op} failed: {e}", type="negative", multi_line=True)
            return False

    def save_rest():
        try:
            rest = R.save_rest()
        except ValueError as e:
            ui.notify(f"Not saved: {e}", type="negative", multi_line=True)
            return
        log(f"rest pose saved: {rest}")
        ui.notify(f"Rest pose saved: {rest}", type="positive")

    async def rest(torque_off):
        try:
            await R.do("rest", q=R.rest, torque_off=torque_off)
        except Exception as e:
            log(f"rest FAILED: {e}")
            ui.notify(f"Go to rest failed: {e}", type="negative", multi_line=True)
            return
        log(R.last)
        ui.notify("At rest, torque off: move the arm by hand." if torque_off and R.link.real else "At rest.",
                  type="warning" if torque_off else "positive")

    async def key(e):
        if not kb.value or not e.action.keydown:
            return
        if e.key.escape:               # not space: it would also flip a focused switch
            return await stop()
        k = e.key.name.lower()
        if R.busy or not R.can_move or A.running:
            return
        if k in JOG_KEYS:
            joint, sign = JOG_KEYS[k]
            try:
                await R.do("jog", joint=joint, delta=sign * JOG_STEP)
            except Exception as err:
                log(f"jog FAILED: {err}")
                ui.notify(f"jog failed: {err}", type="negative", multi_line=True)
        elif k in ("o", "p", "h") and not e.action.repeat:
            await cmd({"o": "open", "p": "close", "h": "home"}[k])
    ui.keyboard(key, ignore=["input", "select", "textarea"])

    def why_not(op):
        t = R.target
        if not R.link.connected:
            return "no rosbridge connection: is ./lab.sh arm running?"
        if R.torque_off:
            return "torque is off: Torque on & home first"
        if A.running:
            return "Auto is running (Auto tab)"
        if R.busy:
            return f"still running: {R.busy}"
        if t is None:
            return "no target: click a piece in the picture"
        if why := R.reach(t["x"], t["y"]):
            return why
        if op == "pick" and t["kind"] != "piece":
            return (f"the click is not within {SNAP_MM:.0f} mm of a piece BOTH cameras see (Live detection on? a "
                    "piece seen by one camera only can't be picked)")
        if op == "place" and t["kind"] != "spot":
            return "a piece is there: click a free spot"
        return None

    async def move(op):
        t = R.target
        if t is None:
            return
        if await cmd(op, (t["x"], t["y"])):
            if op == "pick":
                R.holding = t.get("color") or "?"
                R.target = None
                ui.notify("Now click a free spot to put it", type="info")
            elif op == "place":
                R.holding = None

    async def stop():
        ok, why = await R.stop()
        R.last = "stop: confirmed" if ok else f"stop: NOT confirmed ({why})"
        log(R.last)
        if ok:
            ui.notify("Stopped", type="warning")
        else:
            ui.notify(f"The stop wasn't confirmed ({why}): the arm may still be moving. Power switch!",
                      type="negative", multi_line=True, timeout=0, close_button=True)

    drag = {"zone": None, "from": None, "moved": False}

    def drag_zone(e, flat):
        if e.type == "mousedown":
            drag.update(zone=None, moved=False)
            if show_zones.value and mode.value == "move" and R.T is not None and not A.running:
                drag.update(zone=auto_sort.grab_zone(R.T, *flat, A.zones), **{"from": flat})
            return True
        if e.type == "mouseup":
            c, a = drag["zone"], drag["from"]
            drag["zone"] = None
            if c is not None and np.hypot(flat[0] - a[0], flat[1] - a[1]) >= DRAG_MM:
                new = auto_sort.move_zone(R.T, A.zones[c], a, flat)
                zones.fill({**A.zones, c: new})
                drag["moved"] = True
                log(f"{c} zone dragged to {new}")
                ui.notify(f"{c} zone: direction {new[0]:.0f}°, {new[2]:.0f}–{new[3]:.0f} mm (Save keeps it)")
            return True
        if drag["moved"]:               # the click that ends a drag is not a target click
            drag["moved"] = False
            return True
        return False

    def click(e):
        views = E.views
        if views is None:
            if e.type == "click":
                ui.notify("Calibrate first", type="warning")
            return
        view = views[SIDES.index(side.value)]
        top, flat = click_to_table(view, kind.value, e.image_x, e.image_y)
        if drag_zone(e, flat):
            return
        if mode.value == "fit":         # a click names the board corner the fingertips touch
            fit.pick_corner(*flat)
            return
        d = E.det
        near = []
        for p, st in (d["matched"] if d else []):
            if st is not None and (dist := np.hypot(st[0] - top[0], st[1] - top[1])) < SNAP_MM:
                near.append((dist, p.color, float(st[0]), float(st[1])))
        if near:
            _, color, x, y = min(near)
            R.target = {"kind": "piece", "color": color, "x": x, "y": y}
        else:
            R.target = {"kind": "spot", "x": float(flat[0]), "y": float(flat[1])}
        t = R.target
        both = sum(st is not None for _, st in (d["matched"] if d else []))
        log(f"click -> {t['kind']} {t.get('color', '')} at table ({t['x']:.0f}, {t['y']:.0f}) mm; pieces both cameras "
            f"see: {both}" + "".join(f"; {op}: {why_not(op) or 'ok'}" for op in ("hover", "pick", "place")))
    img.on_mouse(click)

    def target_text():
        t = R.target
        if t is None:
            return "Target: none (click the picture)"
        what = f"{t['color']} piece" if t["kind"] == "piece" else "spot"
        lines = [f"Target: {what} at table ({t['x']:.0f}, {t['y']:.0f}) mm"]
        if R.T is not None:
            rx, ry, rz = R.to_robot(t["x"], t["y"])
            lines.append(f"robot ({rx:.0f}, {ry:.0f}, {rz:.0f}) mm")
        why = R.reach(t["x"], t["y"])
        lines.append("✓ in reach" if why is None else f"✗ {why}")
        if t["kind"] == "spot" and E.det:
            others = [(np.hypot(st[0] - t["x"], st[1] - t["y"]), p.color) for p, st in E.det["matched"] if st is not None]
            if others and (m := min(others))[0] < SPACING_MM:
                lines.append(f"⚠ the {m[1]} piece is {m[0]:.0f} mm away: the open fingers need {SPACING_MM:.0f}")
        op = "pick" if t["kind"] == "piece" else "place"
        if why := why_not(op):
            lines.append(f"{op.capitalize()} is off: {why}")
        if R.air:
            lines.append(f"Air is on: a pick stops {AIR_MM:.0f} mm above the piece and grips nothing")
        return "\n".join(lines)

    def status_text():
        q, grip = R.joints()
        lines = [f"{R.link.label}: " + ("connected" if R.link.connected else
                                         "not connected (start ./lab.sh arm)" if R.link.real else "")]
        if q is None:
            lines.append("joints: no fresh /joint_states")
        else:
            tip = np.array(fk(q))
            lines.append("joints: " + " ".join(f"{v:+.2f}" for v in q) + " rad")
            lines.append(f"fingertips: robot ({tip[0]:.0f}, {tip[1]:.0f}, {tip[2]:.0f}) mm")
            if R.T is not None:
                t = R.to_table(tip)
                lines.append(f"            table ({t[0]:.0f}, {t[1]:.0f}), {t[2]:.0f} mm over it")
        if grip is not None:
            lines.append(f"gripper: {'open' if grip > 0.01 else 'closed' if grip < 0 else 'part open'} ({grip * 1000:.1f} mm)")
        lines.append(f"running: {R.busy}" if R.busy else "idle")
        lines.append(f"last: {R.last}")
        return "\n".join(lines)

    def overlay(view, k):
        w = view.image_size[0] if k == "cam" else view.maps.shape[1]
        s = max(1.0, w / 700)
        z = Draw(view, k)
        if show_zones.value:
            draw_zones(z, R, A)
        out = z.out

        def circle(xyz, r_mm, color, width, label=None, dash=False):
            u, v = to_px(view, k, xyz)
            u2, v2 = to_px(view, k, (xyz[0] + r_mm, xyz[1], xyz[2]))
            r = max(4 * s, float(np.hypot(u2 - u, v2 - v)))
            if not (np.isfinite(u) and np.isfinite(v)):
                return
            out.append(f'<circle cx="{u:.1f}" cy="{v:.1f}" r="{r:.1f}" fill="none" stroke="{color}" '
                       f'stroke-width="{width * s:.1f}"' + (f' stroke-dasharray="{4 * s:.0f}"' if dash else "") + "/>")
            if label:
                out.append(f'<text x="{u + r + 3 * s:.1f}" y="{v - r:.1f}" fill="{color}" font-size="{13 * s:.0f}" '
                           f'font-family="sans-serif" paint-order="stroke" stroke="#000" stroke-width="{3 * s:.1f}">'
                           f'{label}</text>')
        h = view.z
        t = R.target
        if t is not None:
            if t["kind"] == "piece":
                circle((t["x"], t["y"], h), pieces.PIECE_D_MM / 2 + 6, "#facc15", 3, "target")
            else:
                circle((t["x"], t["y"], 0.0), pieces.PIECE_D_MM / 2, "#22d3ee", 3, "put here", dash=True)
        if mode.value == "fit":
            for i, (tab, _) in enumerate(R.points):
                circle(tab, 3, "#ffffff", 2, str(i + 1))
            if fit.corner is not None:
                circle((*fit.corner, 0.0), 6, "#f472b6", 2, "corner")
        tip = R.tip()
        if tip is not None and R.T is not None:
            tt = R.to_table(tip)
            circle(tt, 8, "#fb923c", 3, f"fingertips {tt[2]:.0f} mm")
        return "".join(out)

    shown = {"key": None, "t": 0.0, "svg": None}

    class Panel:
        def tick(self):
            target.text = target_text()
            holding.text = (f"Holding: {R.holding}" + (" (air: nothing gripped)" if R.air else "")) if R.holding else ""
            status.text = status_text()
            torque_banner.set_visibility(R.torque_off)
            b_torque_on.set_enabled(R.link.connected and not R.busy and not A.running)
            air_sw.set_enabled(not A.running)
            air_note.text = "" if R.air else "REAL moves: picks grip, places let go"
            air_note.classes(replace="text-sm text-red-400 font-medium")
            for b in (b_wake, b_home, b_show, b_open, b_close):
                b.set_enabled(R.can_move and not A.running)
            for b in (b_rest, b_rest_off):
                b.set_enabled(R.can_move and not A.running and R.rest is not None)
            b_save_rest.set_enabled(R.joints()[0] is not None and not R.busy)
            rest_note.text = ("rest pose: " + " ".join(f"{v:+.2f}" for v in R.rest) + " rad" if R.rest else
                              "no rest pose saved yet: let the arm fold into its rest (torque off), then Save as rest")
            b_stop.set_enabled(R.link.connected)
            for b, op in ((b_hover, "hover"), (b_pick, "pick"), (b_place, "place")):
                b.set_enabled(why_not(op) is None)
            fit_mode_note.set_visibility(mode.value == "fit")
            hint.text = ("Click the board corner the fingertips touch" if mode.value == "fit" else
                         "Click a piece, or a free spot" if E.views is not None else "Calibrate first")
            fit.tick()
            zones.tick()
            d = E.det
            dkey = d["key"] if d else None
            key = (E.frame_id, dkey, kind.value, side.value)
            if key != shown["key"] and time.monotonic() - shown["t"] >= 0.15:
                shown["key"], shown["t"] = key, time.monotonic()
                k = f"{E.frame_id}-{dkey[0] if dkey else 0}-{dkey[1] if dkey else 0}-{E.params_id}"
                img.set_source(f"/v2img/{kind.value}_{side.value}.jpg?k={k}&lone=0&misses=0")
            views = E.views
            svg = overlay(views[SIDES.index(side.value)], kind.value) if views else ""
            if svg != shown["svg"]:
                shown["svg"] = svg
                img.content = svg
    panel = Panel()
    panel.kb = kb
    return panel


ZONE_SVG = {"red": "#ef4444", "green": "#22c55e", "blue": "#3b82f6"}


class Draw:
    def __init__(self, view, k):
        self.view, self.k, self.out = view, k, []
        self.s = max(1.0, (view.image_size[0] if k == "cam" else view.maps.shape[1]) / 700)

    def svg(self):
        return "".join(self.out)

    def path(self, T, robot_pts, color, width, dash=False, close=False):
        px = [to_px(self.view, self.k, (*auto_sort.table_xy(T, x, y), 0.0)) for x, y in robot_pts]
        px = [f"{u:.1f},{v:.1f}" for u, v in px if np.isfinite(u) and np.isfinite(v)]
        if len(px) > 1:
            self.out.append(f'<{"polygon" if close else "polyline"} points="{" ".join(px)}" fill="none" '
                            f'stroke="{color}" stroke-width="{width * self.s:.1f}"'
                            + (f' stroke-dasharray="{4 * self.s:.0f}"' if dash else "") + "/>")

    def dot(self, xy, r_mm, color, width, dash=False):
        u, v = to_px(self.view, self.k, (*xy, 0.0))
        u2, v2 = to_px(self.view, self.k, (xy[0] + r_mm, xy[1], 0.0))
        if np.isfinite(u) and np.isfinite(v):
            self.out.append(f'<circle cx="{u:.1f}" cy="{v:.1f}" r="{max(3 * self.s, float(np.hypot(u2 - u, v2 - v))):.1f}" '
                            f'fill="none" stroke="{color}" stroke-width="{width * self.s:.1f}"'
                            + (f' stroke-dasharray="{3 * self.s:.0f}"' if dash else "") + "/>")


def ring(r, a0=-180.0, a1=180.0, n=72):
    return [(J1_X + r * cos(np.radians(a)), r * sin(np.radians(a))) for a in np.linspace(a0, a1, n)]


def reach_ring(R):
    if R.T is None:
        return None
    rz = robot_frame.to_robot(R.T, (*auto_sort.table_xy(R.T, J1_X, 0.0), 0.0))[2]
    return R_MIN, max_r(rz + PLACE_Z, rz + GRASP_Z + LIFT, tilts=TILTS[:1]), max_r(rz + GRASP_Z, rz + GRASP_Z + LIFT)


def usable_spots(R, A, color):
    return auto_sort.zone_spots(R.T, color, lambda x, y: not R.reach(x, y) and A.spot_ok(x, y), A.zones)


def draw_zones(d, R, A, spots=True):
    if R.T is None:
        return
    for r in reach_ring(R):
        d.path(R.T, ring(r), "#9ca3af", 1.5, dash=True)
    for c, (mid, half, r0, r1) in A.zones.items():
        d.path(R.T, ring(r0, mid - half, mid + half, 20) + ring(r1, mid + half, mid - half, 20), ZONE_SVG[c], 2.5,
               close=True)
        for xy in (usable_spots(R, A, c) if spots else ()):
            d.dot(xy, pieces.PIECE_D_MM / 2, ZONE_SVG[c], 1, dash=True)


def auto_panel(E: Engine, R: Robot, A: auto_sort.Auto):
    with ui.row().classes("w-full no-wrap gap-3 items-start"):
        with ui.column().classes("flex-1 min-w-0 gap-2"):
            with ui.row().classes("w-full items-center gap-2"):
                kind = ui.toggle({"top": "Top view", "cam": "Camera"}, value="top").props("dense")
                side = ui.toggle({"left": "Left", "right": "Right"}, value="left").props("dense")
            img = ui.interactive_image(sanitize=False).classes("w-full")
            ui.label("Coloured outlines: the zones and their spots (check that blue is on the arm's right, green on its "
                     "left). Grey rings: the arm picks between the inner and outer one (leaning out up to 30° far away), and places "
                     "only inside the middle one (straight down). White: placed this run, yellow: "
                     "the piece being moved.").classes("text-xs opacity-60")
        with ui.column().classes("w-[440px] shrink-0 gap-3"):
            with ui.card().classes("w-full gap-2"):
                ui.label("Auto sort").classes("text-base font-medium")
                ui.label("Blue to the arm's right, green to its left, red in front of it. Pieces can start anywhere "
                         "both cameras see and the arm reaches. Start sorts them all, then stops.") \
                    .classes("text-xs opacity-60")
                with ui.row().classes("w-full items-center gap-2"):
                    air = ui.switch("Air (dry run)").bind_value(R, "air")
                    ask = ui.switch("Ask every second piece", value=True,
                                    on_change=lambda e: setattr(A, "ask_every", auto_sort.ASK_EVERY if e.value else 0))
                air_note = ui.label().classes("text-sm")
                with ui.row().classes("gap-2"):
                    b_start = ui.button("Start", icon="play_arrow", on_click=lambda: A.start()).props("color=positive")
                    b_pause = ui.button("Pause", icon="pause", on_click=lambda: setattr(A, "pause", True)) \
                        .tooltip("Finish the piece in hand, then stop")
                    b_new = ui.button("New run", icon="restart_alt", on_click=lambda: A.reset()).props("flat") \
                        .tooltip("Forget this run's placed pieces and start a new log")
                ui.button("STOP", icon="pan_tool", on_click=lambda: stop()).props("color=negative size=lg") \
                    .classes("w-full")
                state = ui.label().classes("text-sm whitespace-pre-line font-mono")

    with ui.dialog().props("persistent") as dlg, ui.card().classes("items-center gap-6 p-8"):
        ui.label(auto_sort.QUESTION).classes("text-2xl text-center max-w-[520px]")
        with ui.row().classes("gap-4"):
            for c in auto_sort.COLORS:
                ui.button(c.capitalize(), on_click=lambda c=c: A.answer(c)).props(f"color={c} size=xl unelevated")
        with ui.row().classes("gap-2"):
            ui.button("Pause", icon="pause", on_click=lambda: setattr(A, "pause", True)).props("flat") \
                .tooltip("Place this piece, then stop")
            ui.button("STOP", icon="pan_tool", on_click=lambda: stop()).props("color=negative flat")

    async def stop():
        A.stop()
        ok, why = await R.stop()
        R.last = "stop: confirmed" if ok else f"stop: NOT confirmed ({why})"
        log(f"auto: {R.last}")
        if not ok:
            ui.notify(f"The stop wasn't confirmed ({why}): the arm may still be moving. Power switch!",
                      type="negative", multi_line=True, timeout=0, close_button=True)

    def overlay(view, k):
        T = R.T
        if T is None:
            return ""
        d = Draw(view, k)
        draw_zones(d, R, A)
        for xy in A.placed:
            d.dot(xy, pieces.PIECE_D_MM / 2 + 3, "#ffffff", 2.5)
        if A.current and A.running:
            d.dot(A.current, pieces.PIECE_D_MM / 2 + 6, "#facc15", 3)
        return d.svg()

    shown = {"key": None, "t": 0.0, "svg": None}

    class Panel:
        def dialog_tick(self):
            if A.question and not dlg.value:
                dlg.open()
            elif not A.question and dlg.value:
                dlg.close()

        def tick(self):
            running = A.running
            b_start.set_enabled(not running and R.can_move and R.T is not None and E.views is not None)
            b_start.text = "Continue" if A.state == "paused" else "Start"
            b_pause.set_enabled(running and not A.pause)
            b_new.set_enabled(not running)
            air.set_enabled(not running)
            ask.set_enabled(not running)
            air_note.text = ("Air: every move slow, nothing gripped, the pieces stay where they are" if R.air else
                             "REAL moves: picks grip, places let go")
            air_note.classes(replace="text-sm " + ("opacity-70" if R.air else "text-red-400 font-medium"))
            why = ("" if R.T is not None else "no table → robot fit yet (Robot tab)\n") + \
                  ("" if E.views is not None else "not calibrated (Calibration tab)\n") + \
                  ("" if R.can_move or running else f"arm: {arm_chip(R)[0]}\n")
            lines = [f"{A.state}: {A.msg}", f"pieces moved this run: {len(A.placed)}",
                     *(f"out of reach: {c} at ({x:.0f}, {y:.0f})" for c, x, y, _ in A.out[:5])]
            if A.log_path:
                lines.append(f"log: {A.log_path.relative_to(ROOT)}")
            state.text = why + "\n".join(lines)
            d = E.det
            dkey = d["key"] if d else None
            key = (E.frame_id, dkey, kind.value, side.value)
            if key != shown["key"] and time.monotonic() - shown["t"] >= 0.15:
                shown["key"], shown["t"] = key, time.monotonic()
                k = f"{E.frame_id}-{dkey[0] if dkey else 0}-{dkey[1] if dkey else 0}-{E.params_id}"
                img.set_source(f"/v2img/{kind.value}_{side.value}.jpg?k={k}&lone=0&misses=0")
            views = E.views
            svg = overlay(views[SIDES.index(side.value)], kind.value) if views else ""
            if svg != shown["svg"]:
                shown["svg"] = svg
                img.content = svg
    return Panel()


def zone_section(R: Robot, A: auto_sort.Auto):
    ui.label("Drag a zone on the picture to move it (press inside it, let go where it should be). Or type: direction "
             "in degrees from straight ahead, + to the arm's left, − to its right; ±: half the zone's width; from / to: "
             "mm from the arm's base axis. Changes show at once; Save keeps them.") \
        .classes("text-xs opacity-60")
    fields = {}
    with ui.grid(columns="auto 1fr 1fr 1fr 1fr auto").classes("w-full items-center gap-x-2 gap-y-1"):
        for h in ("", "direction °", "± °", "from mm", "to mm", "spots"):
            ui.label(h).classes("text-xs opacity-60")
        for c in auto_sort.COLORS:
            ui.label(c).style(f"color: {ZONE_SVG[c]}").classes("font-medium")
            fields[c] = [ui.number(value=v, step=s, format="%.0f", on_change=lambda _: apply()).props("dense outlined")
                         for v, s in zip(A.zones[c], (5, 5, 10, 10))]
            fields[c].append(ui.label().classes("text-sm font-mono"))
    problems = ui.label().classes("text-sm text-red-400 whitespace-pre-line")
    with ui.row().classes("items-center gap-2"):
        b_save = ui.button("Save", icon="save", on_click=lambda: save()).props("dense")
        b_default = ui.button("Defaults", icon="restart_alt", on_click=lambda: fill(auto_sort.ZONES)).props("dense flat")
        saved = ui.label().classes("text-xs opacity-70")
    state = {"saved": dict(A.zones), "counted": None}

    def fill(zones):
        for c in auto_sort.COLORS:
            for f, v in zip(fields[c], zones[c]):
                f.value = v
        apply()

    def apply():
        if A.running:
            return
        try:
            new = {c: tuple(float(f.value) for f in fields[c][:4]) for c in auto_sort.COLORS}
        except (TypeError, ValueError):
            return          # a field being typed into
        A.zones = new

    def save():
        bad = auto_sort.check_zones(A.zones)
        if bad:
            ui.notify("Not saved: " + "; ".join(bad), type="negative", multi_line=True)
            return
        auto_sort.save_zones(A.zones_path, A.zones)
        state["saved"] = dict(A.zones)
        log(f"zones saved to {A.zones_path}: {A.zones}")
        ui.notify("Zones saved for the next start", type="positive")

    class Section:
        def tick(self):
            for c in auto_sort.COLORS:
                for f in fields[c][:4]:
                    f.set_enabled(not A.running)
            b_save.set_enabled(not A.running)
            b_default.set_enabled(not A.running)
            key = (tuple(A.zones.items()), None if R.T is None else R.T.tobytes(), int(time.monotonic() // 2))
            if key != state["counted"]:
                state["counted"] = key
                for c in auto_sort.COLORS:
                    n = len(usable_spots(R, A, c)) if R.T is not None else None
                    fields[c][4].text = "–" if n is None else str(n)
                    fields[c][4].classes(replace="text-sm font-mono" + (" text-red-400" if n == 0 else ""))
            bad = auto_sort.check_zones(A.zones)
            if R.T is None:
                bad = ["no table → robot fit yet: the zones can't be placed (Table → robot fit below)", *bad]
            elif any(f[4].text == "0" for f in fields.values()):
                bad = [*bad, "a zone with 0 spots: no spot there that the arm reaches and both cameras see"]
            problems.text = "\n".join(bad)
            ring_ = reach_ring(R)
            saved.text = (("unsaved changes" if A.zones != state["saved"] else
                           f"saved: {A.zones_path.name}" if A.zones_path.exists() else "the defaults (nothing saved)") +
                          (f" · picks {ring_[0]:.0f}–{ring_[2]:.0f} mm, places up to {ring_[1]:.0f} mm" if ring_ else ""))
    sec = Section()
    sec.fill = fill
    return sec


def fit_section(E: Engine, R: Robot):
    ui.label("1. The board lies where it was for the calibration capture, clear of the arm. Press Rest & torque "
             "off (or hold the arm and press Torque off), close the fingers by hand so the fingertips meet.\n"
             "2. Touch the fingertips to a board corner, click that corner in the picture (or type it, mm from the "
             "(0, 0) corner the axes mark), Add point.\n"
             "3. 4-6 corners spread over the board, then Save. Accept if every error is under "
             f"{robot_frame.ACCEPT_MM:.0f} mm.\n"
             "Check a saved fit: touch new corners; the 'saved' column is the --check.\n"
             "4. Rest the arm (or hold it still) and press Torque on & home in the Arm card, or restart ./lab.sh arm.") \
        .classes("text-xs opacity-70 whitespace-pre-line")
    with ui.row().classes("items-center gap-2"):
        b_rest = ui.button("Rest & torque off", icon="airline_seat_flat", on_click=lambda: rest()) \
            .props("dense color=warning").tooltip("To the saved rest pose (Arm card), then torque off")
        b_torque = ui.button("Torque off", icon="power_off").props("dense flat").tooltip(
            "Right where it is: hold the arm first, it falls. For when it can't lay itself down")
        live = ui.label().classes("text-sm font-mono")
    with ui.row().classes("items-end gap-2 no-wrap"):
        fx = ui.number("table x mm", format="%.1f").classes("w-28")
        fy = ui.number("table y mm", format="%.1f").classes("w-28")
        b_add = ui.button("Add point", icon="add_location_alt").props("dense")
    table = ui.table(columns=[{"name": "i", "label": "#", "field": "i"},
                              {"name": "table", "label": "table x, y", "field": "table"},
                              {"name": "robot", "label": "fingertips (robot)", "field": "robot"},
                              {"name": "saved", "label": "saved fit", "field": "saved"},
                              {"name": "new", "label": "new fit", "field": "new"}],
                     rows=[]).props("dense flat").classes("w-full")
    result = ui.label().classes("text-sm whitespace-pre-line")
    with ui.row().classes("gap-2"):
        ui.button("Remove last", icon="undo", on_click=lambda: (R.points.pop() if R.points else None, refresh())) \
            .props("dense flat")
        ui.button("Clear", icon="delete_sweep", on_click=lambda: (R.points.clear(), refresh())).props("dense flat")
        b_save = ui.button("Save fit", icon="save").props("dense")

    with ui.dialog() as confirm, ui.card():
        ui.label("Hold the arm first: with torque off its motors let go and it falls.").classes("font-medium")
        ui.label("Afterwards use Torque on & home in the Arm card, or restart ./lab.sh arm (never turn torque "
                 "back on by hand: the arm would snap back to its last command).").classes("text-sm")
        with ui.row().classes("w-full justify-end"):
            ui.button("Cancel", on_click=confirm.close).props("flat")
            ui.button("I'm holding it: torque off", on_click=lambda: torque_off()).props("color=warning")
    b_torque.on_click(confirm.open)

    async def rest():
        try:
            await R.do("rest", q=R.rest, torque_off=True)
        except Exception as e:
            log(f"rest FAILED: {e}")
            ui.notify(f"Rest & torque off failed: {e}", type="negative", multi_line=True)
            return
        log(R.last)
        ui.notify("At rest, torque off: move the arm by hand.", type="warning")

    async def torque_off():
        confirm.close()
        try:
            msg = await run.io_bound(R.link.torque_off)
        except Exception as e:
            ui.notify(f"Torque off failed: {e}", type="negative", multi_line=True)
            return
        if R.link.real:
            R.torque_off = True
        ui.notify(f"Torque off{': ' + msg if msg else ''}. Move the arm by hand.", type="warning")

    def add():
        if fx.value is None or fy.value is None:
            ui.notify("Click the corner in the picture, or type its table x and y", type="warning")
            return
        try:
            R.add_point(fx.value, fy.value)
        except ValueError as e:
            ui.notify(str(e), type="negative")
            return
        st.corner = None
        refresh()
    b_add.on_click(add)

    def save():
        try:
            T = R.save_fit()
        except ValueError as e:
            ui.notify(str(e), type="negative", multi_line=True)
            return
        refresh()
        ui.notify(f"Saved {R.path.name}: table plane at robot z = {T[2, 3]:.1f} mm. The runner uses it now.",
                  type="positive", multi_line=True)
    b_save.on_click(save)

    def refresh():
        saved, T, err, problem = R.fit()
        rows = []
        for i, (tab, rob) in enumerate(R.points):
            rows.append({"i": i + 1, "table": f"{tab[0]:.1f}, {tab[1]:.1f}",
                         "robot": f"{rob[0]:.0f}, {rob[1]:.0f}, {rob[2]:.0f}",
                         "saved": "–" if saved is None else f"{saved[i]:.1f} mm",
                         "new": "–" if err is None else f"{err[i]:.1f} mm"})
        table.rows = rows
        table.update()
        lines = []
        if saved is not None:
            ok = saved.max() < robot_frame.ACCEPT_MM
            lines.append(f"Saved fit: max {saved.max():.1f} mm → " + ("OK" if ok else
                         f"NOT OK, needs < {robot_frame.ACCEPT_MM:.0f} mm"))
        elif R.T is None:
            lines.append("No saved fit yet.")
        if err is not None:
            ok = err.max() < robot_frame.ACCEPT_MM
            lines.append(f"New fit: max {err.max():.1f} mm → " + ("OK" if ok else
                         f"NOT OK, needs < {robot_frame.ACCEPT_MM:.0f} mm") + f"; table plane at robot z = {T[2, 3]:.1f} mm")
        if problem:
            lines.append(problem)
        result.text = "\n".join(lines)
        b_save.set_enabled(T is not None)

    class Fit:
        corner = None

        def pick_corner(self, x, y):
            sq = E.square
            self.corner = (round(x / sq) * sq, round(y / sq) * sq)
            fx.value, fy.value = self.corner

        def tick(self):
            tip = R.tip()
            if tip is None:
                live.text = "no fresh joints"
            elif R.T is not None:
                t = R.to_table(tip)
                live.text = f"fingertips at table ({t[0]:.1f}, {t[1]:.1f}), {t[2]:.1f} mm up"
            else:
                live.text = f"fingertips at robot ({tip[0]:.0f}, {tip[1]:.0f}, {tip[2]:.0f})"
            b_torque.set_enabled(R.link.connected and not R.busy and not R.torque_off)
            b_rest.set_enabled(R.can_move and R.rest is not None)
            b_add.set_enabled(tip is not None)

    st = Fit()
    refresh()
    return st


class Arm3D:
    RADII = (22, 16, 14, 8)     # mm: base column, upper arm, forearm, gripper

    def __init__(self, scene, R: Robot):
        self.scene, self.R = scene, R
        self.objs = None
        self.shown = None

    def _create(self, n):
        with self.scene:
            links = [self.scene.cylinder(r * 1e-3, r * 1e-3, 1.0, 16).material("#a1a1aa" if i else "#52525b")
                     for i, r in enumerate(self.RADII[:n])]
            joints = [self.scene.sphere(0.018).material("#71717a") for _ in range(n - 1)]
            tip = self.scene.sphere(0.007).material("#fb923c")
            label = self.scene.text("arm", "background: rgba(0,0,0,.6); color: #fff; padding: 1px 4px; "
                                           "border-radius: 3px")
        self.objs = links, joints, tip, label

    def tick(self):
        R = self.R
        q, _ = R.joints()
        if R.T is None or q is None:
            if self.objs and self.shown is not None:
                for o in [*self.objs[0], *self.objs[1], self.objs[2], self.objs[3]]:
                    o.visible(False)
                self.shown = None
            return
        key = (tuple(round(v, 3) for v in q), id(R.T))
        if key == self.shown:
            return
        pts = R.to_table(arm_points(q)) * 1e-3
        if self.objs is None:
            self._create(len(pts) - 1)
        links, joints, tip, label = self.objs
        for i, cyl in enumerate(links):
            a, b = pts[i], pts[i + 1]
            d = b - a
            length = float(np.linalg.norm(d))
            y = d / length
            ref = np.array([0.0, 0.0, 1.0]) if abs(y[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            x = np.cross(y, ref)
            x /= np.linalg.norm(x)
            z = np.cross(x, y)
            # three.js cylinders stand along y: turn y onto the link, stretch to its length
            cyl.move(*map(float, (a + b) / 2)).rotate_R(np.c_[x, y, z].tolist()).scale(1, length, 1).visible(True)
        for sph, p in zip(joints, pts[1:-1]):
            sph.move(*map(float, p)).visible(True)
        tip.move(*map(float, pts[-1])).visible(True)
        label.move(*map(float, pts[1])).visible(True)
        self.shown = key


def main():
    ap = argparse.ArgumentParser(description='The lab UI (:8082): setup, calibration, detection, 3D, the arm by hand, and Auto sort.')
    ca.add_source_args(ap)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--host", default="localhost", help="rosbridge host (port 9090)")
    ap.add_argument("--fake-arm", action="store_true", help="a simulated arm instead of ROS (development)")
    args = ap.parse_args()
    E = ca.engine_from_args(args)
    try:
        E.connect()
    except Exception as e:
        print(f"cameras not connected: {e}")
    threading.Thread(target=E.load_captures, daemon=True).start()
    link = SimLink() if args.fake_arm else RosLink(args.host)
    link.start()
    R = Robot(E, link)
    build_ui(E, R, make_auto(E, R))
    app.on_shutdown(E.disconnect)
    ui.run(title="Calibration + robot", port=args.port, reload=False, dark=True, show=False)


if __name__ in {"__main__", "__mp_main__"}:
    main()
