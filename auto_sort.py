# Auto tab logic: sort every detected piece into its colour zone, asking about every second one.
import asyncio
import json
import sys
import time
from datetime import datetime
from math import atan2, cos, degrees, hypot, radians, sin

import numpy as np

import robot_frame      # first: puts ros_ws/src/arm_node on sys.path
from arm_node.kinematics import J1_X  # noqa: E402
from cameras import ROOT

COLORS = ("red", "green", "blue")
# zone: (direction deg, + = arm's left, half width deg, from mm, to mm from the base axis)
ZONES = {"red": (0.0, 35.0, 90.0, 170.0), "blue": (-75.0, 25.0, 115.0, 200.0), "green": (75.0, 25.0, 115.0, 200.0)}
GRID_MM = 42.0                  # between zone spots: SPACING_MM and a little over
SPACING_MM = 40.0               # robot_app's: room for the open fingers between pieces
MATCH_MM = 20.0                 # a detection this close to a position is the piece there (pieces are 35 mm)
ASK_EVERY = 2                   # every second piece is asked about
QUESTION = "Hello, I can't decide where this belongs. Can you help me?"
DETECT_TIMEOUT_S = 20.0


def robot_xy(T, x, y):
    p = robot_frame.to_robot(T, (x, y, 0.0))
    return float(p[0]), float(p[1])


def table_xy(T, rx, ry):
    A, b = T[:2, :2], T[:2, 3]
    return tuple(float(v) for v in np.linalg.solve(A, np.array([rx, ry]) - b))


def polar(rx, ry):
    return hypot(rx - J1_X, ry), degrees(atan2(ry, rx - J1_X))


def load_zones(path):
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError:
        return dict(ZONES)
    zones = {c: tuple(float(v) for v in raw[c]) for c in COLORS}
    if not all(len(z) == 4 for z in zones.values()) or check_zones(zones):
        raise ValueError(f"{path}: {check_zones(zones) or 'each zone needs 4 numbers'}")
    return zones


def save_zones(path, zones):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({c: [round(v, 1) for v in zones[c]] for c in COLORS}, indent=2))


def check_zones(zones):
    bad = []
    for c, (mid, half, r0, r1) in zones.items():
        if not (2 <= half <= 90 and 0 <= r0 < r1 and r1 - r0 >= 20):
            bad.append(f"{c}: half width 2-90 deg, and 'to' at least 20 mm beyond 'from'")
    for i, a in enumerate(COLORS):
        for b in COLORS[i + 1:]:
            (ma, ha, a0, a1), (mb, hb, b0, b1) = zones[a], zones[b]
            if a0 < b1 and b0 < a1 and abs((ma - mb + 180) % 360 - 180) < ha + hb:
                bad.append(f"{a} and {b} overlap")
    return bad


def zone_of(T, x, y, zones=ZONES):
    r, a = polar(*robot_xy(T, x, y))
    for c, (mid, half, r0, r1) in zones.items():
        if r0 - MATCH_MM <= r <= r1 + MATCH_MM and abs((a - mid + 180) % 360 - 180) <= half + 5:
            return c
    return None


def grab_zone(T, x, y, zones, tol_mm=10.0):
    r, a = polar(*robot_xy(T, x, y))
    for c, (mid, half, r0, r1) in zones.items():
        if r0 - tol_mm <= r <= r1 + tol_mm and abs((a - mid + 180) % 360 - 180) <= half + degrees(tol_mm / max(r, 1.0)):
            return c
    return None


def move_zone(T, zone, a, b):
    mid, half, r0, r1 = zone
    (ra, aa), (rb, ab) = polar(*robot_xy(T, *a)), polar(*robot_xy(T, *b))
    dr = max(rb - ra, -r0)                              # 'from' never below the base axis
    return (round((mid + ab - aa + 180) % 360 - 180), half, round(r0 + dr), round(r1 + dr))


def zone_spots(T, color, ok=lambda x, y: True, zones=ZONES):
    mid, half, r0, r1 = zones[color]
    d, n = radians(mid), radians(mid + 90)
    out = []
    for i in range(int(r1 // GRID_MM) + 1):             # along the zone's direction, from the base axis
        for j in range(-int(r1 // GRID_MM), int(r1 // GRID_MM) + 1):     # across it
            rx, ry = J1_X + i * GRID_MM * cos(d) + j * GRID_MM * cos(n), i * GRID_MM * sin(d) + j * GRID_MM * sin(n)
            r, a = polar(rx, ry)
            if r0 <= r <= r1 and abs((a - mid + 180) % 360 - 180) <= half:
                out.append((abs(j), r, table_xy(T, rx, ry)))
    return [p for _, _, p in sorted(out) if ok(*p)]


def near(p, q, mm=MATCH_MM):
    return hypot(p[0] - q[0], p[1] - q[1]) < mm


def choose(T, found, placed, visited, reach, zones=ZONES):
    todo, out = [], []
    for c, x, y in found:
        if (any(near((x, y), p, SPACING_MM) for p in placed) or any(near((x, y), p) for p in visited)
                or zone_of(T, x, y, zones) == c):
            continue
        why = reach(x, y)
        if why:
            out.append((c, x, y, why))
        else:
            todo.append((polar(*robot_xy(T, x, y))[0], c, x, y))
    return (min(todo)[1:] if todo else None), out


def free_spot(spots, taken):
    return next((s for s in spots if all(not near(s, t, SPACING_MM) for t in taken)), None)


class Auto:
    def __init__(self, R, see, spot_ok=lambda x, y: True, log_dir=ROOT / "logs", zones=None, gripped=lambda: True):
        self.R, self.see, self.spot_ok, self.log_dir, self.gripped = R, see, spot_ok, log_dir, gripped
        self.zones = dict(zones or ZONES)
        self.task = None
        self.state, self.msg = "idle", "press Start"
        self.ask_every = ASK_EVERY
        self.question = None            # {"color", "t", "future"} while the operator is asked
        self.pause = False              # finish the piece in hand, then stop
        self.reset()

    def reset(self):
        self.count, self.placed, self.visited, self.out, self.log_path = 0, [], [], [], None
        self.current, self.holding = None, False

    @property
    def running(self):
        return self.task is not None and not self.task.done()

    def log(self, event, **data):
        if self.log_path is None:
            self.log_dir.mkdir(exist_ok=True)
            self.log_path = self.log_dir / f"auto_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
        with self.log_path.open("a") as f:
            f.write(json.dumps({"t": datetime.now().isoformat(timespec="milliseconds"), "event": event, **data}) + "\n")

    def start(self):
        if self.running:
            return
        if self.state == "done":        # a finished run: Start begins a new one
            self.reset()
        self.pause = False
        self.task = asyncio.get_running_loop().create_task(self.run())

    def stop(self):
        if self.running:
            self.task.cancel()

    def answer(self, color):
        q = self.question
        if q and not q["future"].done():
            q["future"].set_result(color)

    async def ask(self, seen):
        fut = asyncio.get_running_loop().create_future()
        self.question, t = {"color": seen, "t": time.monotonic(), "future": fut}, time.monotonic()
        self.state, self.msg = "asking", "waiting for the answer (Red / Green / Blue)"   # no colour: people see this
        self.log("ask", seen=seen, question=QUESTION)
        try:
            ans = await fut
        finally:
            self.question = None
        self.log("answer", seen=seen, answer=ans, rt_s=round(time.monotonic() - t, 3))
        self.state = "running"
        return ans

    async def do(self, op, xy=None):
        self.msg = f"{op}" + (f" at ({xy[0]:.0f}, {xy[1]:.0f})" if xy else "")
        await self.R.do(op, xy)

    async def run(self):
        R, end = self.R, "error"
        self.state = "running"
        last = None             # (color, x, y, spot) of the last piece moved, real moves only
        try:
            if self.log_path is None:
                self.log("start", air=R.air, zones=self.zones, ask_every=self.ask_every)
            else:
                self.log("resume", air=R.air)
            if R.T is None:
                raise RuntimeError("no table → robot fit yet (Robot tab)")
            await self.do("home")
            while True:
                if self.pause:
                    end = "paused"
                    return
                self.msg = "looking"
                found, others = await self.see()
                if last is not None and any(c == last[0] and near((x, y), last[1:3]) and not near((x, y), last[3])
                                            for c, x, y in found):
                    raise RuntimeError(f"the {last[0]} piece at ({last[1]:.0f}, {last[2]:.0f}) is still there after "
                                       "its pick: missed it? Move it by hand, or Start again to retry")
                if check_zones(self.zones):
                    raise RuntimeError("zones: " + "; ".join(check_zones(self.zones)) + " (Robot tab, Zones)")
                nxt, self.out = choose(R.T, found, self.placed, self.visited, R.reach, self.zones)
                if nxt is None:
                    end = "done"
                    return
                color, x, y = nxt
                taken = [p[1:] for p in found if not near(p[1:], (x, y))] + list(others)
                if R.air:               # nothing really placed: the cameras can't see these spots taken
                    taken += self.placed

                def spot_in(zone):
                    return free_spot(zone_spots(R.T, zone, lambda sx, sy: not R.reach(sx, sy) and self.spot_ok(sx, sy),
                                                self.zones), taken)
                asked = self.ask_every and (self.count + 1) % self.ask_every == 0
                for z in (COLORS if asked else (color,)):       # asked: any answer is possible
                    if spot_in(z) is None:
                        raise RuntimeError(f"no free spot left in the {z} zone: clear it, then Start again")
                self.log("pick", color=color, xy=[round(x, 1), round(y, 1)], zone_now=zone_of(R.T, x, y, self.zones))
                self.current = (x, y)
                await self.do("pick", (x, y))
                self.holding = True
                if R.air:               # nothing moved: don't pick it again
                    self.visited.append((x, y))
                await self.do("home")       # carried high, clear of everything on the table
                if not R.air and not self.gripped():
                    self.holding = False
                    raise RuntimeError("the gripper closed on nothing: missed the piece? Check it, then Start again")
                self.count += 1
                zone = color
                if self.ask_every and self.count % self.ask_every == 0:
                    await self.do("show")
                    zone = await self.ask(color)
                spot = spot_in(zone)
                if spot is None:
                    raise RuntimeError(f"no free spot left in the {zone} zone: clear it, then Start again")
                await self.do("place", spot)
                self.holding, self.current = False, None
                self.placed.append(spot)
                self.log("place", color=color, zone=zone, xy=[round(spot[0], 1), round(spot[1], 1)])
                await self.do("home")
                last = None if R.air else (color, x, y, spot)
        except asyncio.CancelledError:
            end = "stopped"
            raise
        except Exception as e:
            self.msg = str(e)
            self.log("error", reason=str(e))
        finally:
            self.state = end
            if end != "error":
                self.msg = {"done": f"done: {len(self.placed)} piece(s) placed" +
                            (f", {len(self.out)} out of reach" if self.out else ""),
                            "paused": "paused: Start carries on", "stopped": "stopped"}[end]
            if self.holding and not R.air:
                self.msg += ". A piece may still be in the gripper: Open gripper on the Robot tab"
            self.holding, self.current = False, None
            self.log(end, placed=len(self.placed), out_of_reach=[list(o) for o in self.out])


def self_test():
    import tempfile
    from pathlib import Path
    from arm_node.kinematics import GRASP_Z, LIFT, vertical

    T = robot_frame.load(ROOT / "synthetic" / "robot_frame.json")

    def reach(x, y):
        rx, ry, rz = robot_frame.to_robot(T, (x, y, 0.0))
        try:
            vertical(rx, ry, rz + GRASP_Z + LIFT, rz + GRASP_Z)
        except ValueError as e:
            return str(e)

    I = np.eye(4)                       # dragging a zone: grab inside it, it follows the pointer in angle and distance
    at = lambda r, deg: (J1_X + r * cos(radians(deg)), r * sin(radians(deg)))
    assert grab_zone(I, *at(150, -75), ZONES) == "blue" and grab_zone(I, *at(150, 180), ZONES) is None
    assert grab_zone(I, *at(205, -75), ZONES) == "blue"         # just past the edge still grabs it
    assert move_zone(I, ZONES["blue"], at(150, -75), at(170, -45)) == (-45, 25.0, 135, 220)
    assert move_zone(I, ZONES["red"], at(150, 0), at(20, 0))[2] == 0          # never past the base axis
    for c in COLORS:                    # every zone: room for a whole run, all reachable, in its own zone
        s = zone_spots(T, c, lambda x, y: not reach(x, y))
        assert len(s) >= 4, (c, len(s))
        assert all(zone_of(T, x, y) == c for x, y in s), c
        assert all(not near(a, b, SPACING_MM) for i, a in enumerate(s) for b in s[i + 1:]), c
    mid = {c: polar(*robot_xy(T, *zone_spots(T, c)[0]))[1] for c in COLORS}
    assert mid["blue"] < -45 and mid["green"] > 45 and abs(mid["red"]) < 15, mid     # right, left, front
    assert table_xy(T, *robot_xy(T, 123.0, -45.0)) == pytest_approx((123.0, -45.0))
    assert check_zones(ZONES) == [], check_zones(ZONES)
    assert check_zones(ZONES | {"green": (-60.0, 25.0, 115.0, 200.0)}) == ["green and blue overlap"]
    assert check_zones(ZONES | {"red": (0.0, 35.0, 170.0, 90.0)})                   # from beyond to
    with tempfile.TemporaryDirectory() as d:                                        # saved zones come back as saved;
        path = Path(d) / "zones.json"                                               # no file: the defaults
        assert load_zones(path) == ZONES
        moved = ZONES | {"red": (10.0, 30.0, 100.0, 160.0)}
        save_zones(path, moved)
        assert load_zones(path) == moved
        path.write_text(json.dumps({c: [0, 30, 100, 160] for c in COLORS}))      # all on top of each other
        try:
            load_zones(path)
        except ValueError:
            pass
        else:
            raise AssertionError("overlapping saved zones should be refused")
    moved_red = ZONES | {"red": (0.0, 20.0, 150.0, 200.0)}                          # a moved zone moves its spots
    assert all(zone_of(T, *xy, moved_red) == "red" for xy in zone_spots(T, "red", zones=moved_red))

    class World:                        # the arm and the table: picks and places move pieces (unless air)
        def __init__(self, pieces, air=False):
            self.pieces, self.air, self.T, self.hand, self.ops = [list(p) for p in pieces], air, T, None, []

        def reach(self, x, y):
            return reach(x, y)

        async def do(self, op, xy=None):
            self.ops.append(op)
            await asyncio.sleep(0)
            if self.air or xy is None:
                return
            if op == "pick":
                p = min(self.pieces, key=lambda p: hypot(p[1] - xy[0], p[2] - xy[1]))
                assert hypot(p[1] - xy[0], p[2] - xy[1]) < 1, (p, xy)
                self.pieces.remove(p)
                self.hand = p
            elif op == "place":
                assert all(hypot(p[1] - xy[0], p[2] - xy[1]) >= SPACING_MM for p in self.pieces), xy
                self.pieces.append([self.hand[0], *xy])
                self.hand = None

    async def see_of(w):
        return [tuple(p) for p in w.pieces], []

    async def rerun(A):
        A.log_dir, A.log_path = Path(tempfile.mkdtemp()), None
        A.start()
        while A.running:
            if A.question:
                A.answer(A.question["color"])
            await asyncio.sleep(0)

    def run(world, answers=(), ask_every=ASK_EVERY):
        answers = list(answers)
        with tempfile.TemporaryDirectory() as d:
            A = Auto(world, lambda: see_of(world), log_dir=Path(d))
            A.ask_every = ask_every

            async def go():
                A.start()
                while A.running:
                    if A.question:
                        A.answer(answers.pop(0) if answers else A.question["color"])
                    await asyncio.sleep(0)
            asyncio.run(go())
            log = [json.loads(line) for line in A.log_path.read_text().splitlines()]
        return A, [e["event"] for e in log], log

    start = [("red", 196.2, -0.8), ("blue", 199.1, -76.9), ("green", 117.7, -80.1), ("red", 131.7, -155.5)]
    w = World(start)
    A, ev, _ = run(w)
    assert A.state == "done", (A.state, A.msg)
    assert all(zone_of(T, x, y) == c for c, x, y in w.pieces), w.pieces        # every piece in its colour's zone
    assert ev.count("pick") == ev.count("place") <= 4 and ev.count("ask") == ev.count("pick") // 2, ev

    w = World(start)                    # an answer overrides the colour, and the piece then stays put
    A, ev, log = run(w, ["blue"] * 4)
    assert A.state == "done" and "ask" in ev and ev.count("pick") == ev.count("place"), (A.msg, ev)
    answered = [e for i, e in enumerate(log) if e["event"] == "place" and log[i - 1]["event"] == "answer"]
    assert answered and all(e["zone"] == "blue" and zone_of(T, *e["xy"]) == "blue" for e in answered), answered

    w = World(start, air=True)          # air: nothing moves, each piece is visited once
    A, ev, _ = run(w)
    assert A.state == "done" and ev.count("pick") == len(A.visited) <= 4 and w.pieces == [list(p) for p in start], ev

    class Butterfingers(World):         # real moves, but the pick misses: the run stops, it doesn't loop
        async def do(self, op, xy=None):
            if op == "pick":
                self.ops.append(op)
                self.hand = ["red", 0, 0]
                return
            await super().do(op, xy)
    w = Butterfingers(start)
    A, _, _ = run(w)
    assert A.state == "error" and "still there" in A.msg and w.ops.count("pick") == 1, (A.state, A.msg)
    asyncio.run(rerun(A))                                        # Start again: it tries that piece again
    assert A.state == "error" and w.ops.count("pick") == 2, (A.state, w.ops)

    first_blue = zone_spots(T, "blue", lambda x, y: not reach(x, y))[0]     # answered back onto its own spot:
    w = World([("red", *first_blue)])                                       # placed, not "missed"
    A, ev, log = run(w, ["blue"], ask_every=1)
    assert A.state == "done" and ev.count("place") == 1, (A.state, A.msg, ev)

    w = World(start)                    # STOP while asking: stopped, question gone, the gripper warning shown
    with tempfile.TemporaryDirectory() as d:
        A = Auto(w, lambda: see_of(w), log_dir=Path(d))

        async def stop_at_question():
            A.start()
            while not A.question:
                await asyncio.sleep(0)
            A.stop()
            try:
                await A.task
            except asyncio.CancelledError:
                pass
        asyncio.run(stop_at_question())
    assert A.state == "stopped" and A.question is None and "gripper" in A.msg, (A.state, A.msg)

    w = World([("blue", 0.0, 400.0)])   # out of reach: reported, not tried
    A, ev, _ = run(w)
    assert A.state == "done" and len(A.out) == 1 and "pick" not in ev, (A.msg, ev)
    w = World(start)                    # Start after done: a new run, not "no free spot"
    A, _, _ = run(w, ask_every=0)
    n = len(A.placed)
    w.pieces = [list(p) for p in start]
    asyncio.run(rerun(A))
    assert A.state == "done" and len(A.placed) == n, (A.state, A.msg, len(A.placed), n)

    blue_spots = zone_spots(T, "blue", lambda x, y: not reach(x, y))     # zone full: noticed before the pick
    w = World([start[1]])
    with tempfile.TemporaryDirectory() as d:
        A = Auto(w, lambda: asyncio.sleep(0, ([tuple(p) for p in w.pieces], blue_spots)), log_dir=Path(d))
        asyncio.run(rerun(A))
    assert A.state == "error" and "blue zone" in A.msg and "pick" not in w.ops and not A.holding, (A.msg, w.ops)
    A.see = lambda: see_of(w)                                               # cleared: Start again works
    asyncio.run(rerun(A))
    assert A.state == "done" and w.ops.count("place") == 1, (A.state, A.msg)

    green_spots = zone_spots(T, "green", lambda x, y: not reach(x, y))   # asked: every zone needs a free spot
    w = World([start[0]])
    with tempfile.TemporaryDirectory() as d:
        A = Auto(w, lambda: asyncio.sleep(0, ([tuple(p) for p in w.pieces], green_spots)), log_dir=Path(d))
        A.ask_every = 1
        asyncio.run(rerun(A))
    assert A.state == "error" and "green zone" in A.msg and "pick" not in w.ops, (A.msg, w.ops)

    w = World(start)                    # the gripper closed on nothing: stop before asking anyone
    with tempfile.TemporaryDirectory() as d:
        A = Auto(w, lambda: see_of(w), log_dir=Path(d), gripped=lambda: False)
        A.ask_every = 1
        asyncio.run(rerun(A))
    assert A.state == "error" and "nothing" in A.msg and "show" not in w.ops and "gripper:" not in A.msg, A.msg

    class Slippy(World):                # a placed piece lands 30 mm off its spot: still placed, not re-sorted
        async def do(self, op, xy=None):
            await super().do(op, xy)
            if op == "place" and xy is not None:
                self.pieces[-1][1] += 30.0
    w = Slippy([start[0]])
    A, ev, _ = run(w, ["blue"], ask_every=1)
    assert A.state == "done" and ev.count("pick") == 1, (A.msg, ev)

    from arm_node.kinematics import PLACE_Z, straight_down

    def down_ok(x, y):                  # robot_app's spots: placed straight down only
        rx, ry, rz = robot_frame.to_robot(T, (x, y, 0.0))
        try:
            straight_down(rx, ry, rz + GRASP_Z + LIFT, rz + PLACE_Z)
            return True
        except ValueError:
            return False
    far = ZONES | {"red": (0.0, 35.0, 115.0, 280.0)}
    s = zone_spots(T, "red", down_ok, far)
    assert s and max(polar(*robot_xy(T, *p))[0] for p in s) <= 220, s
    print("auto_sort self-test ok")


def pytest_approx(v, tol=1e-6):
    class Approx:
        def __eq__(self, other):
            return all(abs(a - b) < tol for a, b in zip(other, v))
    return Approx()


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        sys.exit("usage: auto_sort.py --self-test")
