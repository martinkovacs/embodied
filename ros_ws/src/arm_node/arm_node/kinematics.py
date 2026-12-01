# OpenMANIPULATOR-X kinematics (mm, rad): gripper straight down, leaning out for far spots.  python3 kinematics.py = self-test
from math import acos, atan2, ceil, cos, hypot, pi, radians, sin

J1_X, J2_Z = 12.0, 76.5         # joint1 axis x; joint2 height (17 + 59.5)
UP_X, UP_Z = 24.0, 128.0        # joint2 -> joint3 at q2 = 0
FOREARM = 124.0                 # joint3 -> joint4
TOOL = 146.7                    # joint4 -> fingertips: measure on the real arm
LIMITS = [(-pi, pi), (-1.5, 1.5), (-1.5, 1.4), (-1.7, 1.97)]
R_MIN = 80.0                    # closer to the base the fingers hit it
GRASP_Z = 5.0                   # fingertips just above the table, fingers around most of the 30 mm piece
PLACE_Z = GRASP_Z + 3.0         # release a little above where it was picked up
LIFT = 60.0                     # approach and retreat this much above GRASP_Z, clear of the 30 mm pieces
PLACE_RISE = 50.0               # after a place, up this much more before swinging away, clear of the pieces
CLEAR = 45.0                    # fingertips stay this high while travelling
MAX_TILT = 30                   # degrees: far spots get the gripper leaning out from straight down, at most this
TILTS = [radians(d) for d in range(MAX_TILT + 1)]    # tried in order: the least tilt that works wins

# Tune in the lab.
HOME = [0.0, -1.0, 0.7, 0.3]    # ROBOTIS "home" (SRDF); check that it hides no piece from either camera
SHOW = [0.0, -0.3, -0.3, 0.6]   # gripper level, held out along +x at ~28 cm; turn joint1 toward the participant

UPPER = hypot(UP_X, UP_Z)
LEAN = atan2(UP_X, UP_Z)        # upper arm's forward lean at q2 = 0


def fk(q):
    q1, q2, q3, q4 = q
    r = UP_X * cos(q2) + UP_Z * sin(q2) + FOREARM * cos(q2 + q3) + TOOL * cos(q2 + q3 + q4)
    z = J2_Z - UP_X * sin(q2) + UP_Z * cos(q2) - FOREARM * sin(q2 + q3) - TOOL * sin(q2 + q3 + q4)
    return J1_X + r * cos(q1), r * sin(q1), z


def _ik(x, y, z, tilt=0.0):
    r = hypot(x - J1_X, y)
    wr, dz = r - TOOL * sin(tilt), z + TOOL * cos(tilt) - J2_Z     # the wrist, seen from joint2
    d = hypot(wr, dz)
    if not (r >= R_MIN and abs(UPPER - FOREARM) < d < UPPER + FOREARM):     # fail closed: nan can't pass
        raise ValueError("the arm can't stretch that far")
    shoulder = acos((UPPER ** 2 + d ** 2 - FOREARM ** 2) / (2 * UPPER * d))      # upper arm vs joint2->wrist
    elbow = acos((UPPER ** 2 + FOREARM ** 2 - d ** 2) / (2 * UPPER * FOREARM))   # inner angle at joint3
    up = atan2(dz, wr) + shoulder       # upper arm elevation
    q = (atan2(y, x - J1_X), pi / 2 - LEAN - up, pi / 2 + LEAN - elbow, up + elbow - pi / 2 - tilt)
    for i, (v, (lo, hi)) in enumerate(zip(q, LIMITS)):
        if not lo <= v <= hi:
            raise ValueError(f"needs joint{i + 1} = {v:.2f} rad")
    return q


def _column(x, y, zs, tilts=TILTS):
    err = None
    for t in tilts:                     # one tilt for the whole column: the wrist doesn't turn on the way down
        try:
            return [_ik(x, y, z, t) for z in zs]
        except ValueError as e:
            err = err or e              # the straight-down reason is the one to report
    raise err


def ik(x, y, z):
    try:
        return _column(x, y, [z])[0]
    except ValueError as e:
        r = hypot(x - J1_X, y)
        if not r >= R_MIN:
            raise ValueError(f"out of reach: ({x:.0f}, {y:.0f}, {z:.0f}) mm is too close, {r:.0f} mm from the base "
                             f"axis (at least {R_MIN:.0f})") from None
        raise ValueError(f"out of reach: ({x:.0f}, {y:.0f}, {z:.0f}) mm, {r:.0f} mm from the base axis; at this "
                         f"height the gripper (leaning out up to {MAX_TILT}°) reaches {R_MIN:.0f} to {max_r(z):.0f} mm ({e})") from None


def max_r(*zs, tilts=TILTS):
    for r in range(int(UPPER + FOREARM + TOOL), int(R_MIN) - 1, -1):
        try:
            _column(J1_X + r, 0.0, zs, tilts)
            return float(r)
        except ValueError:
            pass
    return 0.0


def path_min_z(q_from, q_to, n=50):
    return min(fk(tuple(a + (b - a) * i / n for a, b in zip(q_from, q_to)))[2] for i in range(n + 1))


def check_travel(q_from, q_to, table_z=0.0):
    low = path_min_z(q_from, q_to) - table_z
    if not (low >= CLEAR):              # fail closed: nan can't pass
        raise ValueError(f"lowest fingertip clearance {low:.0f} mm over the table, needs {CLEAR:.0f} mm; "
                         "travel from a higher pose (lift straight up first)")


def vertical(x, y, z_from, z_to, step=5.0):
    n = ceil(abs(z_to - z_from) / step)
    heights = [z_from + (z_to - z_from) * i / n for i in range(n + 1)] if n else [z_from]
    try:
        return _column(x, y, heights)
    except ValueError:
        pass
    for z in heights:                   # name the height that fails, or say no one tilt fits them all
        try:
            ik(x, y, z)
        except ValueError as e:
            raise ValueError(f"{e}, at height {z:.1f} mm") from None
    raise ValueError(f"out of reach: ({x:.0f}, {y:.0f}) mm, no single gripper tilt reaches from {heights[0]:.0f} "
                     f"to {heights[-1]:.0f} mm")


def straight_down(x, y, z_from, z_to, step=5.0):     # placing: a tilted descent can clip the piece next to it
    n = ceil(abs(z_to - z_from) / step)
    _column(x, y, [z_from + (z_to - z_from) * i / max(n, 1) for i in range(n + 1)], TILTS[:1])



def rise(x, y, q, z_from, z_to, step=5.0):     # straight up from q, keeping its tilt, as high toward z_to as reachable
    for t in TILTS:
        try:
            if max(abs(a - b) for a, b in zip(_ik(x, y, z_from, t), q)) < 1e-6:
                break
        except ValueError:
            pass
    else:
        return []
    out, n = [], ceil(abs(z_to - z_from) / step)
    for i in range(1, n + 1):
        try:
            out.append(_ik(x, y, z_from + (z_to - z_from) * i / n, t))
        except ValueError:
            break
    return out


LIFT_RECOVERY = "hold the arm, ./lab.sh torque-off, move it up by hand, then restart ./lab.sh arm"


def lift_path(q_now, table_z, op_xy=None):
    x, y, z = fk(q_now)
    msg = (f"arm at ({x:.0f}, {y:.0f}, {z:.0f}) mm over the table cannot be lifted by a command (a home does "
           f"the same lift): clear the table around the arm, then send wake")
    try:
        px, py = (op_xy if op_xy is not None and hypot(x - op_xy[0], y - op_xy[1]) <= 10.0 else (x, y))
        z0 = max(z, table_z + GRASP_Z)
        pts = vertical(px, py, z0, table_z + GRASP_Z + LIFT)
        first = pts[0]
    except ValueError:
        raise ValueError(msg) from None
    if not (path_min_z(q_now, first) > z - 2.0):        # fail closed: the straight line may dig into the table
        raise ValueError(msg)
    return pts


def heights(q):
    _, q2, q3, q4 = q
    elbow = J2_Z - UP_X * sin(q2) + UP_Z * cos(q2)
    wrist = elbow - FOREARM * sin(q2 + q3)
    return elbow, wrist, wrist - TOOL * sin(q2 + q3 + q4)


def _seg_gap(a, b, c, d):
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def to_seg(p, q, r):    # point p to segment q-r
        vx, vy = r[0] - q[0], r[1] - q[1]
        t = max(0.0, min(1.0, ((p[0] - q[0]) * vx + (p[1] - q[1]) * vy) / (vx * vx + vy * vy)))
        return hypot(p[0] - q[0] - t * vx, p[1] - q[1] - t * vy)

    if side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0:
        return 0.0
    return min(to_seg(a, c, d), to_seg(b, c, d), to_seg(c, a, b), to_seg(d, a, b))


def self_gap(q):
    _, q2, q3, q4 = q
    base, j2 = (0.0, 0.0), (0.0, J2_Z)
    j3 = (UP_X * cos(q2) + UP_Z * sin(q2), J2_Z - UP_X * sin(q2) + UP_Z * cos(q2))
    j4 = (j3[0] + FOREARM * cos(q2 + q3), j3[1] - FOREARM * sin(q2 + q3))
    tip = (j4[0] + TOOL * cos(q2 + q3 + q4), j4[1] - TOOL * sin(q2 + q3 + q4))
    return min(_seg_gap(j4, tip, j2, j3), _seg_gap(j4, tip, base, j2), _seg_gap(j3, j4, base, j2))


SELF_CLEAR = 45.0


def wake_path(q_now, q_to=HOME, step=0.1):
    floor = min(*heights(q_now), *heights(q_to)) - 2.0
    gap = min(SELF_CLEAR, self_gap(q_now)) - 1.0

    def clear(a, b, n):
        qs = (tuple(m + (w - m) * i / n for m, w in zip(a, b)) for i in range(1, n + 1))
        return all(min(heights(q)) >= floor and self_gap(q) >= gap for q in qs)

    start, q_to = tuple(q_now), tuple(q_to)
    # also catches nan. 0.05 rad of slack: a limp arm resting on a mechanical stop reads just past the URDF limit
    if not all(lo - 0.05 <= v <= hi + 0.05 for v, (lo, hi) in zip(start, LIMITS)):
        raise ValueError(f"joints {[round(v, 2) for v in start]} are outside their limits: {LIFT_RECOVERY}")
    came, queue = {(0, 0, 0): None}, [(0, 0, 0)]
    at = lambda k: (start[0], *(start[j + 1] + k[j] * step for j in range(3)))
    for k in queue:                             # appended to while iterating: breadth-first
        if clear(at(k), q_to, 40):
            pts = [q_to]
            while came[k] is not None:
                pts.insert(0, at(k))
                k = came[k]
            return pts
        for j in range(3):
            for d in (-1, 1):
                n = tuple(v + d * (i == j) for i, v in enumerate(k))
                lo, hi = LIMITS[j + 1]
                if n not in came and lo <= at(n)[j + 1] <= hi and clear(at(k), at(n), 2):
                    came[n] = k
                    queue.append(n)
    raise ValueError(f"no way up from here without going lower first: {LIFT_RECOVERY}")


def travel_moves(q, q_to, table_z=0.0, op_xy=None):
    lift = [] if fk(q)[2] >= table_z + CLEAR else lift_path(q, table_z, op_xy)     # fails closed on nan
    check_travel(lift[-1] if lift else q, q_to, table_z)
    return [lift, [q_to]] if lift else [[q_to]]


def wake_moves(q, table_z=0.0, op_xy=None):
    try:
        return travel_moves(q, HOME, table_z, op_xy)
    except ValueError:
        return [wake_path(q)]


def check_rest(rest):
    try:
        rest = [float(v) for v in rest]
    except (TypeError, ValueError):
        raise ValueError(f"rest pose: 4 joint angles, got {rest!r}") from None
    if len(rest) != 4:
        raise ValueError(f"rest pose: 4 joint angles, got {len(rest)}")
    wake_path(rest)                                     # nan, past the limits, or no way up: its ValueError
    return rest


def rest_moves(q, rest, table_z=0.0, op_xy=None):
    rest = check_rest(rest)
    down = [*reversed(wake_path(rest)[:-1]), tuple(rest)]   # wake_path ends at HOME, where the travel leaves the arm
    return [*travel_moves(q, HOME, table_z, op_xy), down]


JOG_MAX = 0.2                   # rad: the largest single keyboard step


def jog(q, joint, delta, table_z=0.0):
    if joint not in (1, 2, 3, 4) or not abs(delta) <= JOG_MAX:      # fail closed: nan can't pass
        raise ValueError(f"jog: joint 1-4 and |delta| <= {JOG_MAX} rad, got joint {joint!r}, delta {delta!r}")
    to = list(q)
    lo, hi = LIMITS[joint - 1]
    to[joint - 1] = min(max(q[joint - 1] + delta, lo), hi)      # a step past the limit stops at it
    if abs(to[joint - 1] - q[joint - 1]) < 1e-3:
        raise ValueError(f"joint{joint} is at its limit ({lo:.2f} .. {hi:.2f} rad)")
    low_now, low = fk(q)[2] - table_z, path_min_z(q, to) - table_z
    if low < GRASP_Z and low < low_now:
        raise ValueError(f"fingertips would go down to {low:.0f} mm over the table (lowest allowed {GRASP_Z:.0f} mm)")
    if self_gap(to) < SELF_CLEAR and self_gap(to) < self_gap(q):
        raise ValueError("the gripper would come too close to the arm's own base or upper arm")
    return to


if __name__ == "__main__":
    assert max(abs(a - b) for a, b in zip(fk((0, 0, 0, 0)), (J1_X + UP_X + FOREARM + TOOL, 0, J2_Z + UP_Z))) < 1e-9
    assert CLEAR <= LIFT
    approaches = []
    for r in range(100, 211, 10):               # the pick/place workspace must be reachable...
        for yaw in (-1.0, -0.5, 0.0, 0.5, 1.0):
            for z in (5.0, GRASP_Z + LIFT):     # grasp and approach heights
                p = (J1_X + r * cos(yaw), r * sin(yaw), z)
                q = ik(*p)
                assert max(abs(a - b) for a, b in zip(fk(q), p)) < 1e-9, p   # ...and land exactly there
                assert abs(q[1] + q[2] + q[3] - pi / 2) < 1e-12, p          # gripper straight down
                if z == GRASP_Z + LIFT:
                    approaches.append(q)
    home, show = tuple(HOME), tuple(SHOW)
    for a in approaches:                        # travel passes from home/show...
        check_travel(home, a)
        check_travel(show, a)
    for i, a in enumerate(approaches):          # ...and from every approach pose to any other
        for b in approaches[i + 1:]:
            check_travel(a, b)
    for a in approaches:                        # the approach -> grasp descent is flagged, not travelled
        x, y, _ = fk(a)
        try:
            check_travel(a, ik(x, y, GRASP_Z))
        except ValueError:
            continue
        raise AssertionError("descent to GRASP_Z should be rejected by check_travel")
    for z in (5.0, GRASP_Z + LIFT):             # max_r is the edge ik() reports: just inside works, just outside not
        ik(J1_X + max_r(z), 0.0, z)
        try:
            ik(J1_X + max_r(z) + 1.0, 0.0, z)
        except ValueError as e:
            assert f"to {max_r(z):.0f} mm" in str(e), str(e)
        else:
            raise AssertionError(f"just past max_r({z}) should be out of reach")
    for p in ((J1_X + 330, 0, 5), (J1_X + 50, 0, 5), (J1_X + 310, 0, 65), (float("nan"), 0, 5)):
        try:
            ik(*p)
        except ValueError:
            continue
        raise AssertionError(f"{p} should be out of reach")

    edge = max_r(GRASP_Z, GRASP_Z + LIFT)      # far spots: the gripper leans out, one tilt per column
    assert 290 <= edge <= 305, edge
    down = max_r(GRASP_Z, GRASP_Z + LIFT, tilts=TILTS[:1])     # placing stays straight down: the old, shorter reach
    assert 200 <= down <= 220, down
    straight_down(J1_X + down, 0, GRASP_Z + LIFT, GRASP_Z)
    try:
        straight_down(J1_X + down + 5, 0, GRASP_Z + LIFT, GRASP_Z)
    except ValueError:
        pass
    else:
        raise AssertionError("straight_down past its edge")
    for r, need in ((90, 50), (150, 50), (180, 50), (down, 25), (280, 0)):     # after a place, the lab table 33 mm
        tz = -33.0                                                              # below the robot's 0: straight up,
        up = tz + GRASP_Z + LIFT                                                # same tilt, at least `need` mm
        q = vertical(J1_X + r, 30, tz + PLACE_Z, up)[-1]
        pts = rise(J1_X + r, 30, q, up, up + PLACE_RISE)
        assert all(abs(fk(p)[0] - J1_X - r) < 0.5 and abs(fk(p)[1] - 30) < 0.5 for p in pts), r
        assert (fk(pts[-1])[2] - up if pts else 0) >= need - 0.5, (r, len(pts))
        assert all(abs(sum(p[1:]) - sum(q[1:])) < 1e-6 for p in pts), r
    assert rise(J1_X + 150, 0, HOME, 50, 100) == []     # not on that spot's column: nothing
    tilts = []
    for r in (215.0, 250.0, 280.0, edge):
        for yaw in (-1.0, 0.0, 1.0):
            x, y = J1_X + r * cos(yaw), r * sin(yaw)
            col = vertical(x, y, GRASP_Z + LIFT, GRASP_Z)
            t = {round(pi / 2 - q[1] - q[2] - q[3], 9) for q in col}
            assert len(t) == 1 and 0 < min(t) <= radians(MAX_TILT) + 1e-9, (r, t)
            assert all(max(abs(a - b) for a, b in zip(fk(q), (x, y, z))) < 1e-9
                       for q, z in zip(col, (GRASP_Z + LIFT - 5.0 * i for i in range(len(col))))), r
            check_travel(home, col[0])
            tilts.append(min(t))
    assert tilts == sorted(tilts), tilts            # further out leans more
    q = ik(J1_X + 150.0, 0.0, GRASP_Z)              # close spots stay straight down
    assert abs(q[1] + q[2] + q[3] - pi / 2) < 1e-12

    def drift(q_from, q_to, x, y, n=20):
        qs = (tuple(m + (w - m) * i / n for m, w in zip(q_from, q_to)) for i in range(n + 1))
        return max(hypot(p[0] - x, p[1] - y) for p in map(fk, qs))

    for a in approaches:                        # vertical(): interpolating between its waypoints keeps the
        x, y, _ = fk(a)                         # fingertip over (x, y), so the descent touches nothing sideways
        for z_to in (GRASP_Z, PLACE_Z):
            pts = vertical(x, y, GRASP_Z + LIFT, z_to)
            assert max(abs(m - w) for m, w in zip(fk(pts[0]), (x, y, GRASP_Z + LIFT))) < 1e-9, pts[0]
            assert max(drift(p, q, x, y) for p, q in zip(pts, pts[1:])) < 0.5, (x, y, z_to)
    for r in (250.0, edge):                     # tilted columns too
        pts = vertical(J1_X + r, 0.0, GRASP_Z + LIFT, GRASP_Z)
        assert max(drift(p, q, J1_X + r, 0.0) for p, q in zip(pts, pts[1:])) < 0.5, r
    try:                                        # an unreachable column names the height
        vertical(J1_X + 350.0, 0.0, GRASP_Z + LIFT, GRASP_Z)
    except ValueError as e:
        assert f"{GRASP_Z + LIFT:.1f}" in str(e), str(e)
    else:
        raise AssertionError("vertical: out-of-reach height should raise")

    a, g = (ik(J1_X + 210.0, 0.0, GRASP_Z + LIFT), ik(J1_X + 210.0, 0.0, GRASP_Z))
    mid = min((tuple(m + (w - m) * i / 100 for m, w in zip(a, g)) for i in range(101)),   # a stop mid-descent:
              key=lambda q: abs(fk(q)[2] - 20.0))                                        # drifted joint line, ~20 mm
    pts = lift_path(mid, 0.0, (J1_X + 210.0, 0.0))
    assert all(hypot(fk(p)[0] - (J1_X + 210.0), fk(p)[1]) < 1e-9 for p in pts), pts      # climbs over the op spot
    assert abs(fk(pts[0])[2] - fk(mid)[2]) < 0.01 and abs(fk(pts[-1])[2] - (GRASP_Z + LIFT)) < 1e-9
    pts = lift_path(ik(J1_X + 150.0, 40.0, GRASP_Z + 10.0), 0.0)                         # a plain low pose lifts
    assert abs(fk(pts[-1])[2] - (GRASP_Z + LIFT)) < 1e-9
    for q in ((0.17, 1.47, 1.37, 0.21), (-0.61, 0.53, 1.26, -1.45)):                     # tilted/hand-moved: no
        try:                                                                            # command can lift, the
            lift_path(q, 0.0)                                                           # straight line digs in
        except ValueError as e:
            assert "wake" in str(e) and "home" in str(e), str(e)
        else:
            raise AssertionError(f"{q} should be unrecoverable by lift_path")
    assert self_gap(home) > SELF_CLEAR and self_gap(show) > SELF_CLEAR
    assert self_gap((0.0, 1.47, 1.37, 0.21)) == 0.0             # gripper folded back through the base column
    for q in ((0.0, 1.5, -1.2, -0.2), (-0.61, 0.53, 1.26, -1.45), (1.0, 1.0, 1.0, 1.0), (0.0, 1.2, 0.9, 0.3),
              (0.0, -1.5, 1.4, 0.3)):                           # lying stretched out, tilted, folded on the base
        pts, floor = wake_path(q), min(heights(q)) - 2.0        # poses no home could lift: wake_path does, nothing
        gap = min(SELF_CLEAR, self_gap(q)) - 2.0                # dips on the way and the arm stays clear of itself
        assert pts[-1] == home, pts
        for a, b in zip([q, *pts], pts):
            for c in (tuple(m + (w - m) * i / 50 for m, w in zip(a, b)) for i in range(51)):
                assert min(heights(c)) > floor - 1.0 and self_gap(c) > gap, (q, c)
    assert wake_path(home) == [home]
    assert wake_path((0.0, 0.0, 0.0, 0.0)) == [home]            # from above home (fake hardware starts here): down to it
    try:
        wake_path((0.0, 3.0, 0.0, 0.0))
    except ValueError:
        pass
    else:
        raise AssertionError("joints outside their limits should be refused")
    assert wake_path((0.0, 1.0, 1.43, 0.0))[-1] == home         # resting on joint3's end stop, just past its limit
    assert wake_moves(home) == [[HOME]]
    low = ik(J1_X + 150.0, 40.0, GRASP_Z + 10.0)                # a low pose home can lift: straight up, then home
    assert wake_moves(low) == [lift_path(low, 0.0), [HOME]]
    lying = (0.0, 1.5, -1.2, -0.2)                              # one it can't: joint by joint
    assert wake_moves(lying) == [wake_path(lying)]

    # laying down at a saved rest pose: home, then down to it, never lower than it, never into the arm tighter
    for rest in ((0.0, 1.0, 1.43, 0.0), (0.0, 1.5, 1.4, -1.0), (0.0, 0.85, 0.6, -1.45), lying):   # folded on the
        moves = rest_moves(home, rest)                                                         # base, lying out
        assert moves[0] == [HOME] and moves[-1][-1] == rest, moves
        floor, gap = min(heights(rest)) - 2.0, min(SELF_CLEAR, self_gap(rest)) - 1.0
        for a, b in zip([home, *moves[-1]], moves[-1]):
            for c in (tuple(m + (w - m) * i / 50 for m, w in zip(a, b)) for i in range(51)):
                assert min(heights(c)) > floor - 1.0 and self_gap(c) > gap, (rest, c)
        assert tuple(wake_moves(rest)[-1][-1]) == home          # and it wakes from there again
    assert rest_moves(low, lying)[0] == lift_path(low, 0.0)     # a low arm lifts first, as a home does
    for bad in ((0.0, 1.0, 1.4), (0.0, 3.0, 0.0, 0.0), (0.0, float("nan"), 0.0, 0.0), "rest", None):
        try:
            check_rest(bad)
        except ValueError:
            continue
        raise AssertionError(f"rest pose {bad!r} should be refused")

    assert jog(home, 1, 0.1) == [0.1, *HOME[1:]]                # keyboard: a plain step turns one joint
    assert jog((3.1, *HOME[1:]), 1, 0.1)[0] == pi               # the step past a limit ends on it...
    for args in ((home, 2, 0.3), (home, 5, 0.1), (home, 1, float("nan")), ((pi, *HOME[1:]), 1, 0.1),
                 (ik(J1_X + 150.0, 0.0, GRASP_Z + 2.0), 2, 0.05)):
        try:
            jog(*args)
        except ValueError:
            continue
        raise AssertionError(f"jog{args[1:]} should be refused")
    low = ik(J1_X + 150.0, 0.0, GRASP_Z + 2.0)                  # already low: a step up is still allowed
    assert fk(jog(low, 2, -0.05))[2] > fk(low)[2]
    print("kinematics ok")
