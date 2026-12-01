# The lab gripper's motor range, and lab.launch.py's fix of ROBOTIS' robot description with it.
#   python3 gripper.py             self-test
#   ./lab.sh gripper               measure the range again (ROS side stopped): prints the two numbers for below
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
                                # TURN (about half open), it reads a whole turn low. arm_node refuses the gripper then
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


def measure(port_name="/dev/ttyUSB0"):
    from dynamixel_sdk import PacketHandler, PortHandler
    port, pk = PortHandler(port_name), PacketHandler(2.0)
    if not (port.openPort() and port.setBaudRate(1000000)):
        sys.exit(f"can't open {port_name}: is the USB adapter plugged in, and ./lab.sh arm stopped?")
    try:
        res, err = pk.write1ByteTxRx(port, ID, 64, 0)       # torque off: the gripper only, nothing falls
        if res or err:
            sys.exit(f"gripper motor (ID {ID}) doesn't answer: {pk.getTxRxResult(res) if res else pk.getRxPacketError(err)}")
        limit, alarm = pk.read2ByteTxRx(port, ID, 38)[0], pk.read1ByteTxRx(port, ID, 70)[0]
        print(f"current limit {limit} (want {CURRENT_LIMIT}), hardware alarm {alarm} (want 0: 32 = overload, "
              f"cleared by switching the arm off and on)")

        def pos():
            t = pk.read4ByteTxRx(port, ID, 132)[0]
            return t - (1 << 32) if t >= 1 << 31 else t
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
    for bad in ("", sample + sample):
        try:
            patch(bad)
        except RuntimeError:
            continue
        raise AssertionError("a description without exactly one of each should be refused")
    print("gripper ok")
