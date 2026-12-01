# ROS 2 node: JSON commands on /arm/cmd -> arm and gripper motions, answers on /arm/status.
import json
import time
from math import isfinite

import rclpy
import rclpy.task
from action_msgs.msg import GoalStatus
from action_msgs.srv import CancelGoal
from control_msgs.action import FollowJointTrajectory, GripperCommand
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool
from trajectory_msgs.msg import JointTrajectoryPoint

from arm_node.kinematics import (GRASP_Z, HOME, LIFT, PLACE_RISE, PLACE_Z, SHOW, jog, rest_moves, rise, travel_moves,
                                 vertical, wake_moves)

JOINTS = ["joint1", "joint2", "joint3", "joint4"]
OPEN, CLOSED = 0.019, -0.01
GRIP_PIECE = -0.008             # a pick closes to here: 2 mm past where a piece stops the lab fingers (-6 mm), firm
GRIP_SLACK = 0.005              # m: a gripper reading further outside CLOSED..OPEN is a motor turn off: refused
EMPTY_MARGIN = 0.001            # ended within this of GRIP_PIECE = nothing held: the line (-7 mm) sits 1 mm from both
MAX_SPEED = 0.6                 # rad/s, for the joint that moves most
AIR_SPEED = 0.25                # rad/s, the same for dry runs and hovers
AIR_MM = 40.0                   # dry run: picks and places stop this much higher
MIN_MOVE_S = 1.0
GOAL_ACCEPT_S = 5.0             # a live controller answers this fast
CANCEL_ACK_S = 2.0              # stop: how long the controller may take to answer its cancel request
RESULT_EXTRA_S = 5.0            # arm goal result: trajectory duration + this
GRIP_RESULT_S = 5.0             # gripper goal result
ARRIVE_RAD = 0.15               # a finished move must have brought every joint this close to its target
JOINT_STALE_S = 1.0             # /joint_states: without a reading fresher than this, nothing may move
TORQUE_SERVICE = "/dynamixel_hardware_interface/set_dxl_torque"     # what ./lab.sh torque-off calls
TORQUE_ANSWER_S = 5.0           # the torque service answers this fast
HOLD_RAD = 0.05                 # torque_on: the limp arm may drift this much during the hold, no more
TORQUE_SETTLE_S = 0.5           # torque_on: after torque on, wait this long, then check that nothing jumped


class GripperStuck(RuntimeError):
    pass


def trajectory(q_from, points, speed=MAX_SPEED):
    qs = [list(q_from)] + [list(p) for p in points]
    ts = [0.0]
    for a, b in zip(qs, qs[1:]):
        ts.append(ts[-1] + max(max(abs(m - n) for m, n in zip(a, b)) / speed, 0.05))
    if ts[-1] < MIN_MOVE_S:                 # scale up, keeping the pacing
        ts = [t * MIN_MOVE_S / ts[-1] for t in ts]
    out = []
    for i, q in enumerate(qs):
        if 0 < i < len(qs) - 1:
            t0, t2 = ts[i - 1], ts[i + 1]   # central difference over the neighbour segment times
            v = [(n - m) / (t2 - t0) for m, n in zip(qs[i - 1], qs[i + 1])]
        else:
            v = [0.0] * len(JOINTS)
        out.append(JointTrajectoryPoint(positions=q, velocities=v,
                                        time_from_start=Duration(seconds=ts[i]).to_msg()))
    return out, ts[-1]


class ArmNode(Node):
    def __init__(self):
        super().__init__("arm_node")
        self.arm = ActionClient(self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")
        self.gripper = ActionClient(self, GripperCommand, "/gripper_controller/gripper_cmd")
        self.torque = self.create_client(SetBool, TORQUE_SERVICE)
        self.status = self.create_publisher(String, "/arm/status", 10)
        self.q = None                   # current arm joints, from /joint_states
        self.q_at = None                # time.monotonic() when the last valid q came in
        self.grip_at = None             # the gripper joint, m, from /joint_states
        self.table_z = 0.0              # z of the table surface at the last pick/place spot
        self.table_known = False        # no pick/place/hover yet: table_z is a guess, the approach checks its own
        self.op_xy = None               # (x, y) of the running (or last interrupted) pick/place: the lift home
        self.goal = None                # running controller goal, cancelled by stop
        self.sending = None             # the goal request in flight, while its acceptance is awaited
        self.adrift = None              # a timed-out goal (handle) or request (future) that may yet move the arm
        self.busy = self.stopped = False
        self.speed = MAX_SPEED          # of the running command
        self.create_subscription(JointState, "/joint_states", self.on_joints, 10)
        # reentrant: a stop has to get through while a command is still awaiting the controllers
        self.create_subscription(String, "/arm/cmd", self.on_cmd, 10, callback_group=ReentrantCallbackGroup())

    def on_joints(self, msg):
        pos = dict(zip(msg.name, msg.position))
        if "gripper_left_joint" in pos:
            self.grip_at = pos["gripper_left_joint"]
        if not any(j in pos for j in JOINTS):
            return
        if all(j in pos and isfinite(pos[j]) for j in JOINTS):
            self.q, self.q_at = [pos[j] for j in JOINTS], time.monotonic()
        else:
            self.q = None               # the last full reading may predate the fault: don't move from it

    def joints(self):
        if self.q is None:
            raise RuntimeError("no valid /joint_states (all reported arm joints, all finite)")
        if (age := time.monotonic() - self.q_at) > JOINT_STALE_S:
            raise RuntimeError(f"/joint_states is {age:.1f} s old (over {JOINT_STALE_S:.0f} s)")
        return self.q

    async def on_cmd(self, msg):
        cmd = {}
        try:
            self.get_logger().info(f"cmd: {msg.data}")     # with the reply lines: what was asked, and why it failed
            cmd = json.loads(msg.data)
            if cmd["op"] == "stop":
                await self.on_stop(cmd)
                return
            if self.busy:
                raise RuntimeError("busy")
            self.busy, self.stopped = True, False
            try:
                self.reply(cmd, "started")
                state, reason = await self.settle_adrift()
                if state != "done":
                    raise RuntimeError(f"an earlier goal may still move the arm (check it, then restart arm_node): "
                                       f"{reason}")
                await self.run(cmd)
            finally:
                self.busy = False
            self.reply(cmd, "done")
        except Exception as e:  # bad command, out of reach, controller error, timeout, stopped
            self.reply(cmd, "failed", str(e))

    async def on_stop(self, cmd):
        self.stopped = True
        try:
            state, reason = await self._stop_outcome()
        except Exception as e:          # failed timer, rclpy error: still answer, never raise into the spin
            state, reason = "failed", f"stop: {e}"
        self.reply(cmd, state, reason)

    async def settle_adrift(self):
        adrift = self.adrift
        if adrift is None:
            return "done", None
        if isinstance(adrift, rclpy.task.Future):
            if not adrift.done():
                return "failed", "an earlier goal request is still unanswered"
            adrift = adrift.result()
            if not adrift.accepted:
                self.adrift = None
                return "done", None
        state, reason = await self.cancelled(adrift)
        if state == "done":
            self.adrift = None
        return state, reason

    async def _stop_outcome(self):
        if self.adrift is not None:     # never beside a running goal: a command settles this before it moves
            return await self.settle_adrift()
        handle = self.goal
        if handle is None:
            fut = self.sending          # a command is still awaiting acceptance: don't lose the stop here, or
            if fut is None:             # its goal, if it lands at all, can never be cancelled and verified
                return "done", None     # nothing running
            try:                        # bounded like send()'s own acceptance wait, then cancel and verify
                handle = await self.await_ft(fut, GOAL_ACCEPT_S, "goal acceptance")
            except TimeoutError:
                return "failed", f"stop: goal acceptance still pending after {GOAL_ACCEPT_S:.0f} s"
            except Exception as e:      # no answer to go on: don't claim nothing was accepted
                return "failed", f"stop: goal request failed, acceptance unknown: {e}"
            if not handle.accepted:     # rejected: nothing is moving
                return "done", None
        return await self.cancelled(handle)

    async def cancelled(self, handle):
        res = await self.await_ft(handle.cancel_goal_async(), CANCEL_ACK_S, "cancel request")
        code = CancelGoal.Response      # old-style names in Humble: the cancel answer's class
        if res.return_code == code.ERROR_NONE and res.goals_canceling:
            return "done", None         # the controller is cancelling the goal
        if res.return_code == code.ERROR_GOAL_TERMINATED:
            return "done", None         # already finished: the arm holds where the goal left it, not moving
        if res.return_code == code.ERROR_NONE:  # accepted call but nothing to cancel: rejected upstream
            return "failed", "stop: the controller would not cancel the goal (rejected or unknown goal id)"
        why = {code.ERROR_REJECTED: "rejected", code.ERROR_UNKNOWN_GOAL_ID: "unknown goal id"}.get(
            res.return_code, f"return code {res.return_code}")
        return "failed", f"stop: the controller would not cancel the goal ({why})"

    def reply(self, cmd, state, reason=None):
        out = {"id": cmd.get("id") if isinstance(cmd, dict) else None, "state": state}
        if reason is not None:
            out["reason"] = reason
        self.status.publish(String(data=json.dumps(out)))
        self.get_logger().info(json.dumps(out))

    async def run(self, cmd):
        op, air = cmd["op"], bool(cmd.get("air"))
        self.speed = AIR_SPEED if air or op in ("hover", "wake", "jog", "rest", "torque_on") else MAX_SPEED
        if op == "home":
            await self.travel(HOME, self.table_z)
        elif op == "rest":
            await self.rest(cmd.get("q"), bool(cmd.get("torque_off")))
        elif op == "torque_on":
            await self.torque_on()
        elif op == "wake":
            for points in wake_moves(self.joints(), self.table_z, self.op_xy):
                await self.move(points)
        elif op == "show":
            await self.travel(SHOW, self.table_z)
        elif op == "open":
            await self.grip(OPEN)
        elif op == "close":
            await self.grip(CLOSED)
        elif op == "jog":
            await self.move([jog(self.joints(), int(cmd["joint"]), float(cmd["delta"]), self.table_z)])
        elif op == "hover":
            if cmd.get("z") is None:
                raise ValueError("hover needs z (table surface height at (x, y) in the robot frame, mm)")
            table_z = float(cmd["z"])
            q = vertical(float(cmd["x"]), float(cmd["y"]), table_z + GRASP_Z + LIFT, table_z + GRASP_Z)[0]   # the pick's own tilt
            visit_z = max(self.table_z, table_z) if self.table_known else table_z
            self.table_z, self.table_known = table_z, True
            await self.travel(q, visit_z)
        elif op in ("pick", "place"):
            if cmd.get("z") is None:        # the table height varies over the layout: assuming 0 would dig in
                raise ValueError(f"{op} needs z (table surface height at (x, y) in the robot frame, mm)")
            x, y = float(cmd["x"]), float(cmd["y"])
            table_z = float(cmd["z"])
            # descent and ascent solved before anything moves, so an unreachable spot fails cleanly
            up_z, down_z = table_z + GRASP_Z + LIFT, table_z + (GRASP_Z if op == "pick" else PLACE_Z) + (AIR_MM if air else 0)
            descent, ascent = vertical(x, y, up_z, down_z), vertical(x, y, down_z, up_z)
            # the approach must clear both tables (the runner checks the max). Before the first op the last table is
            # unknown: its 0.0 guess sits 33 mm above the lab table, and would refuse every first pick
            visit_z = max(self.table_z, table_z) if self.table_known else table_z
            self.op_xy, self.table_z, self.table_known = (x, y), table_z, True  # for the recovery lift of an interrupted op
            await self.travel(descent[0], visit_z)  # approach is a checked travel move; descent/ascent is not
            if op == "pick":
                await self.grip(OPEN)       # only now: a still-held piece isn't dropped from the approach height
            await self.move(descent)
            if op == "pick":
                res = await self.grip(GRIP_PIECE)
                if not air and res.result.position <= GRIP_PIECE + EMPTY_MARGIN:  # shortcut: goal_tolerance 10 mm ends the close early, so this rarely fires; check on the real arm
                    await self.move(ascent)                     # clear the piece level before failing
                    raise RuntimeError("gripper closed on nothing: missed the piece")
            else:
                try:
                    await self.grip(OPEN)
                except GripperStuck:
                    await self.move(ascent)     # still holding the piece: up with it before failing
                    raise
            await self.move(ascent)
            if op == "place":              # higher before swinging over the placed pieces
                extra = rise(x, y, ascent[-1], up_z, up_z + PLACE_RISE)
                if extra:
                    await self.move(extra)
            self.op_xy = None
        else:
            raise ValueError(f"unknown op {op!r}")

    def check_torque_service(self):
        if not self.torque.service_is_ready():
            raise RuntimeError(f"no torque service ({TORQUE_SERVICE}): a fake arm has none, or the driver is down")

    async def set_torque(self, on):
        res = await self.await_ft(self.torque.call_async(SetBool.Request(data=on)), TORQUE_ANSWER_S,
                                  f"torque {'on' if on else 'off'}")
        if not res.success:
            raise RuntimeError(f"the driver would not turn torque {'on' if on else 'off'}: {res.message}")

    async def rest(self, q, torque_off):
        if q is None:
            raise ValueError("rest needs q: the saved rest pose (robot_app.py: Save as rest)")
        if torque_off:
            self.check_torque_service()
        for points in rest_moves(self.joints(), q, self.table_z, self.op_xy):   # all planned before anything moves
            await self.move(points)
        if torque_off:
            if self.stopped:
                raise RuntimeError("stopped")
            await self.set_torque(False)

    async def torque_on(self):
        self.check_torque_service()
        q = list(self.joints())
        # the controller's command := where the arm is: torque on then holds it there instead of snapping back
        await self.move([q])
        drift = max(abs(a - b) for a, b in zip(self.joints(), q))
        if drift > HOLD_RAD:
            raise RuntimeError(f"the arm moved {drift:.2f} rad during the hold (over {HOLD_RAD:.2f}): let it rest "
                               "on something, or hold it still, and try again. Torque is still off")
        if self.stopped:
            raise RuntimeError("stopped")
        await self.set_torque(True)
        await self.sleep(TORQUE_SETTLE_S)
        jump = max(abs(a - b) for a, b in zip(self.joints(), q))
        if jump > ARRIVE_RAD:
            raise RuntimeError(f"the arm jumped {jump:.2f} rad when torque came on: STOP, hold the arm, torque off "
                               "and restart ./lab.sh arm")
        for points in wake_moves(self.joints(), self.table_z, self.op_xy):
            await self.move(points)

    async def sleep(self, seconds):
        done = rclpy.task.Future(executor=self.executor)
        timer = self.create_timer(seconds, lambda: done.done() or done.set_result(None))
        try:
            await done
        finally:
            timer.cancel()
            self.destroy_timer(timer)

    async def travel(self, q, table_z):
        for points in travel_moves(self.joints(), q, table_z, self.op_xy):
            await self.move(points)

    async def move(self, points):
        pts, total = trajectory(self.joints(), points, self.speed)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINTS
        goal.trajectory.points = pts
        res = await self.send(self.arm, goal, total + RESULT_EXTRA_S, "arm goal")
        if res.status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError(f"arm controller: status {res.status} {res.result.error_string}")
        # the ROBOTIS controller runs open loop: it reports success on time alone, also for motors that never moved
        q = self.joints()
        if max(abs(a - b) for a, b in zip(q, points[-1])) > ARRIVE_RAD:
            raise RuntimeError(f"the arm did not get there: joints {[round(v, 2) for v in q]}, target "
                               f"{[round(v, 2) for v in points[-1]]}. A blinking motor LED means overload: "
                               "switch the arm's power off and on, then restart ./lab.sh arm")

    async def grip(self, position):
        g = self.grip_at
        if g is None:
            raise RuntimeError("no gripper position on /joint_states yet")
        if not (isfinite(g) and CLOSED - GRIP_SLACK <= g <= OPEN + GRIP_SLACK):
            raise RuntimeError(
                f"the gripper reads {g * 1000:.0f} mm, outside its "
                f"{CLOSED * 1000:.0f} to {OPEN * 1000:.0f} mm: a whole motor turn off, as when switched on with the "
                "gripper open (arm_node/gripper.py). Hold the arm and restart ./lab.sh arm: it puts that right at "
                "start; if it says it couldn't, read why there")
        goal = GripperCommand.Goal()
        goal.command.position = position
        res = await self.send(self.gripper, goal, GRIP_RESULT_S, "gripper goal")
        # opening must really open: the controller also ends a goal whose fingers never moved (stalled), and
        # without this check that came back as "done". Closing may stall on a piece, so it isn't checked here.
        r = res.result
        if position >= OPEN and (res.status != GoalStatus.STATUS_SUCCEEDED or not r.reached_goal):
            raise GripperStuck(f"the gripper didn't open: it stopped at {r.position * 1000:.0f} mm, wanted "
                               f"{position * 1000:.0f} mm{' (stalled)' if r.stalled else ''}. Gripper motor (ID 15) "
                               f"LED blinking? Overload: hold the arm, power off and on, restart ./lab.sh arm")
        return res

    async def send(self, client, goal, result_timeout, what):
        if self.stopped:
            raise RuntimeError("stopped")
        if not client.server_is_ready():
            raise RuntimeError("controller not running (ros2 control list_controllers)")
        fut = client.send_goal_async(goal)
        self.sending = fut                     # a stop before acceptance waits for this answer too
        try:
            handle = await self.await_ft(fut, GOAL_ACCEPT_S, f"{what} acceptance")
        except TimeoutError as e:
            def cancel_late(f):                # a goal accepted this late must not move the arm for a command
                try:                           # whose caller is already gone; a failed request has no handle
                    if (h := f.result()).accepted:
                        h.cancel_goal_async()
                except Exception:
                    pass
            fut.add_done_callback(cancel_late)
            self.adrift = fut
            raise RuntimeError(str(e)) from None    # no handle yet: the goal request itself is dropped
        finally:
            self.sending = None                # settled either way: a later stop still sees self.goal
        if not handle.accepted:
            raise RuntimeError("goal rejected")
        self.goal = handle
        try:
            res = await self.await_ft(handle.get_result_async(), result_timeout, f"{what} result")
        except TimeoutError as e:
            handle.cancel_goal_async()  # tell the controller to stop on the way out too
            self.adrift = handle        # and the next command or stop verifies that it did
            raise RuntimeError(str(e)) from None
        finally:
            self.goal = None
        if self.stopped:
            raise RuntimeError("stopped")
        return res

    async def await_ft(self, fut, timeout, what):
        done = rclpy.task.Future(executor=self.executor)

        def settle(*_):                 # future callbacks are called with the future, timers' with nothing
            if not done.done():
                done.set_result(None)

        timer = self.create_timer(timeout, settle)
        fut.add_done_callback(settle)
        try:
            await done
        finally:
            timer.cancel()
            self.destroy_timer(timer)   # through the node: Timer.destroy() would stay in its timer list
        if not fut.done():
            raise TimeoutError(f"{what}: no answer from the controller in {timeout:.0f} s")
        return fut.result()


def main():
    rclpy.init()
    try:
        rclpy.spin(ArmNode())
    except KeyboardInterrupt:
        pass
