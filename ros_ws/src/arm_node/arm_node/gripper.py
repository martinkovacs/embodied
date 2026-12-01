# The lab gripper's motor range, and lab.launch.py's fix of ROBOTIS' robot description with it.
#   python3 gripper.py             self-test
#   ./lab.sh gripper               measure the range again (ROS side stopped): prints the two numbers for below
#   gripper.py --fix-turn          ./lab.sh arm, before the driver starts: puts the reading on the right motor turn
#
# The lab arm's gripper is assembled mirrored to ROBOTIS' design: opening turns its motor (ID 15) the other way, over
# a different range, so with ROBOTIS' own numbers every Open drove the closed jaws harder shut until the motor
# tripped its overload alarm. Measured 2026-12-01 by hand, torque off, motor ticks (4096 a turn, 2048 = 0 rad):
import re
import sys
import time
from math import pi

CLOSED_TICKS = 3498             # fingers touching
OPEN_TICKS = 4833               # fully open, on the end stop
OPEN_BACKOFF = 20               # ticks: the joint's 0.019 (OPEN) stops this short of the end stop, not pushing on it
TURN = 4096                     # the motor counts turns only while powered: switched on with the gripper open past
                                # TURN (about half open), it reads a whole turn low. fix_turn() corrects that at each
                                # start (Homing Offset, kept in the motor), and arm_node refuses the gripper if not
MARGIN = 150                    # ticks: a reading this far outside CLOSED..OPEN is still on the right turn
ID, CURRENT_LIMIT = 15, 300     # 300 x 2.69 mA: set in the motor (EEPROM), so a stall can't trip the overload alarm


def rad(ticks):
    return (ticks - 2048) * 2 * pi / TURN


def patch(urdf):
    # ROBOTIS maps revolute_min -> prismatic_min (-0.01, closed) and revolute_max -> prismatic_max (0.019, open)
    for name, ticks in (("revolute_min", CLOSED_TICKS), ("revolute_max", OPEN_TICKS - OPEN_BACKOFF)):
        urdf, n = re.subn(rf'(<param name="{name}">)[^<]*(</param>)', rf"\g<1>{rad(ticks):.4f}\g<2>", urdf)
        if n != 1:
            raise RuntimeError(f"ROBOTIS' robot description has {n} '{name}' params, expected 1: its gripper "
                               f"settings changed, check arm_node/gripper.py against it")
    return urdf


def turns_off(p):
    # whole turns to add to reading p to bring it into the gripper's range: None if no number of them does
    for k in range(-3, 4):
        if CLOSED_TICKS - MARGIN <= p + k * TURN <= OPEN_TICKS + MARGIN:
            return k
    return None


def signed(v):
    return v - (1 << 32) if v >= 1 << 31 else v


def fix_turn(port_name="/dev/ttyUSB0"):
    from dynamixel_sdk import PacketHandler, PortHandler
    port, pk = PortHandler(port_name), PacketHandler(2.0)
    if not (port.openPort() and port.setBaudRate(1000000)):
        return f"can't open {port_name}"
    try:
        p, res, err = pk.read4ByteTxRx(port, ID, 132)
        if res or err:
            return f"gripper motor (ID {ID}) doesn't answer"
        p = signed(p)
        k = turns_off(p)
        if k is None:
            return f"gripper reads {p} ticks, on no turn of its range {CLOSED_TICKS}..{OPEN_TICKS}: ./lab.sh gripper"
        if k == 0:
            print(f"gripper: reads {p} ticks, in its range")
            return None
        if pk.read1ByteTxRx(port, ID, 64)[0]:
            return "gripper motor torque is on: its offset can't be set (the driver refuses to start anyway)"
        h = signed(pk.read4ByteTxRx(port, ID, 20)[0])
        res, err = pk.write4ByteTxRx(port, ID, 20, (h + k * TURN) & 0xFFFFFFFF)     # Homing Offset (EEPROM)
        if res or err:
            return f"setting the gripper's offset failed: {pk.getTxRxResult(res) if res else pk.getRxPacketError(err)}"
        now = signed(pk.read4ByteTxRx(port, ID, 132)[0])
        why = "switched on open" if k > 0 else "last start's offset, switched on closed this time"
        print(f"gripper: read {p} ticks, {k:+d} turn(s) off ({why}): offset {h} -> {h + k * TURN}, now reads {now}")
        return None if turns_off(now) == 0 else f"gripper still reads {now} after the offset"
    finally:
        port.closePort()


def measure(port_name="/dev/ttyUSB0"):
    from dynamixel_sdk import PacketHandler, PortHandler
    port, pk = PortHandler(port_name), PacketHandler(2.0)
    if not (port.openPort() and port.setBaudRate(1000000)):
        sys.exit(f"can't open {port_name}: is the USB adapter plugged in, and ./lab.sh arm stopped?")
    try:
        res, err = pk.write1ByteTxRx(port, ID, 64, 0)       # torque off: the gripper only, nothing falls
        if res or err:
            sys.exit(f"gripper motor (ID {ID}) doesn't answer: {pk.getTxRxResult(res) if res else pk.getRxPacketError(err)}")
        pk.write4ByteTxRx(port, ID, 20, 0)                  # no offset from fix_turn: the bare motor's numbers
        limit, alarm = pk.read2ByteTxRx(port, ID, 38)[0], pk.read1ByteTxRx(port, ID, 70)[0]
        print(f"current limit {limit} (want {CURRENT_LIMIT}), hardware alarm {alarm} (want 0: 32 = overload, "
              f"cleared by switching the arm off and on)")

        def pos():
            return signed(pk.read4ByteTxRx(port, ID, 132)[0])
        got = {}
        for what in ("CLOSED", "OPEN"):
            print(f"\n>>> Move the gripper by hand to FULLY {what} and hold it there (8 s)")
            for s in range(8, 0, -1):
                print(f"   {s} s   ticks {pos()}")
                time.sleep(1)
            got[what] = pos()
    finally:
        port.closePort()
    c, o = got["CLOSED"], got["OPEN"]
    print(f"\nCLOSED_TICKS = {c}\nOPEN_TICKS = {o}\n(now: {CLOSED_TICKS} and {OPEN_TICKS}; put new ones in "
          f"ros_ws/src/arm_node/arm_node/gripper.py, then restart ./lab.sh arm)")
    if abs(o - c) < 800:
        print("WARNING: under 800 ticks between them: was the gripper really moved all the way, both times?")


if __name__ == "__main__":
    if "--measure" in sys.argv:
        measure()
        sys.exit()
    if "--fix-turn" in sys.argv:
        problem = fix_turn()
        sys.exit(f"WARNING: {problem}" if problem else 0)
    sample = ('<param name="revolute_to_prismatic_dxl">dxl5</param>\n<param name="revolute_max">-1.52</param>\n'
              '<param name="revolute_min">0.92</param>\n<param name="prismatic_max">0.019</param>\n')
    out = patch(sample)
    assert f'"revolute_min">{rad(CLOSED_TICKS):.4f}<' in out and f'"revolute_max">{rad(OPEN_TICKS - 20):.4f}<' in out, out
    assert "dxl5" in out and '"prismatic_max">0.019<' in out, out

    def mm(ticks):                  # the driver's own conversion, with the patched numbers
        lo, hi = rad(CLOSED_TICKS), rad(OPEN_TICKS - OPEN_BACKOFF)
        return (-0.01 + (rad(ticks) - lo) * 0.029 / (hi - lo)) * 1000
    assert abs(mm(CLOSED_TICKS) + 10) < 1e-9 and abs(mm(OPEN_TICKS - OPEN_BACKOFF) - 19) < 1e-9
    assert 19 < mm(OPEN_TICKS) < 20                                  # the end stop: just past OPEN
    assert mm(OPEN_TICKS - TURN) < -50                               # switched on open: far outside, refused
    assert turns_off(CLOSED_TICKS) == turns_off(OPEN_TICKS) == turns_off(4000) == 0  # in range: nothing to do
    assert turns_off(OPEN_TICKS - TURN) == 1 and turns_off(100) == 1                 # switched on open: +1 turn
    assert turns_off(CLOSED_TICKS + TURN) == -1                     # last time's +1 offset, switched on closed
    assert turns_off(2500) is None                                   # nowhere in the range: left alone
    assert (OPEN_TICKS + MARGIN) - (CLOSED_TICKS - MARGIN) < TURN    # so one turn fits at most: never ambiguous
    for bad in ("", sample + sample):
        try:
            patch(bad)
        except RuntimeError:
            continue
        raise AssertionError("a description without exactly one of each should be refused")
    print("gripper ok")
