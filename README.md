# embodied — robot trust experiment

A robot arm (OpenMANIPULATOR-X, ROS 2 Humble) sorts coloured pieces (Ø35 × 30 mm; red, blue, green)
into colour zones. Per trial a script makes it do the task correctly, make a mistake, or hold the piece up and
ask the participant (*"Is this red?"*). Everything is logged for the trust analysis.

- Architecture diagram: [`docs/architecture.html`](docs/architecture.html)
- One trial as a flowchart: [`docs/trial-flow.html`](docs/trial-flow.html)

## How it fits together

| Part | Where it runs | Files |
|---|---|---|
| Vision: 2 RGB cameras → piece colour + position in table mm | host (the lab PC) | `pieces.py`, `stereo_calib.py`, `calib_app.py` |
| Table → robot coordinates | host | `robot_frame.py`, `calib_data/robot_frame.json` |
| One app for all of it: calibration, detection, 3D, the arm by hand, and **Auto** (sorts every piece it sees into colour zones, asking about every second one) | host | `robot_app.py`, `auto_sort.py` |
| Experiment: trial state machine, scenarios, log, operator panel | host | `runner.py`, `scenarios/`, `layouts/`, `participants.csv` |
| Spoken answers: microphone → Silero VAD → Canary-1B-v2 (transcribe.cpp) | host | `speech.py`, `models/` |
| Arm motions: `/arm/cmd` JSON → inverse kinematics → ROBOTIS controllers | ROS 2 (the lab PC, or Docker for a rehearsal) | `ros_ws/src/arm_node/` |

The host talks to ROS only through **rosbridge** (websocket, port 9090). That's why the same host code runs
against the simulator, the ROBOTIS fake hardware, or the real arm: only `--host` changes.

## 1. Setup (once)

The lab's cameras are Basler a2A1920, read through `pypylon` (OpenCV can't see them; webcams still work by number).

Needs: Docker Desktop, Python 3.11+ (3.13 and 3.14 tested), git. Works on Apple Silicon (the container is amd64 and
runs under Rosetta, because Gazebo Classic has no arm64 build) and on Linux.

```bash
git clone https://github.com/martinkovacs/embodied.git && cd embodied
python3 -m venv venv && venv/bin/pip install -r requirements.txt
mkdir -p models && cd models                            # speech models (~1.1 GB, gitignored)
curl -LO https://huggingface.co/handy-computer/canary-1b-v2-gguf/resolve/main/canary-1b-v2-Q8_0.gguf
curl -LO https://huggingface.co/handy-computer/silero-vad-v6.2-gguf/resolve/main/silero-vad-v6.2-F32.gguf
cd ..
cd docker && docker compose up -d --build && cd ..     # first build ~15-30 min
```

Keep the clone out of iCloud-synced folders (`~/Documents`, `~/Desktop` on a Mac): Docker can't read files
that iCloud has evicted.

Build our ROS package inside the container (again after changing `ros_ws/src`):

```bash
docker exec robot-arm bash -c "source /opt/ros/humble/setup.bash && source /opt/omx_ws/install/setup.bash && cd /ws && colcon build --symlink-install"
```

## 2. Try it without any hardware

Self-tests, no ROS needed:

```bash
venv/bin/python runner.py --self-test
venv/bin/python robot_frame.py --self-test
venv/bin/python auto_sort.py --self-test
venv/bin/python speech.py --self-test
python3 ros_ws/src/arm_node/arm_node/kinematics.py
```

Full run on the ROBOTIS **fake hardware** (simulated joints, no physics): open a shell in the container with
`docker exec -it robot-arm bash` and start the three processes (each in its own shell, or with `&`):

```bash
source /opt/ros/humble/setup.bash && source /opt/omx_ws/install/setup.bash && source /ws/install/setup.bash
ros2 launch open_manipulator_x_bringup fake.launch.py start_rviz:=false use_sim:=false
ros2 launch rosbridge_server rosbridge_websocket_launch.xml
ros2 run arm_node arm_node
```

Then on the host:

```bash
venv/bin/python runner.py --participant P00 --block 1 --vision synthetic
```

and open the operator panel at <http://localhost:8081>. Press **Start**. The pieces come from the synthetic
images in `synthetic/` and are tracked as the arm moves them, because nothing really moves on fake hardware.
`--arm fake` runs the same without ROS at all. `--vision` is required, so a real-arm run can't silently use the
synthetic images; `--vision cameras` always uses `layouts/lab.yaml`.

**The robot's voice** comes from the WAVs in `audio/` (`ask_red.wav`, `ask_blue.wav`, `ask_green.wav`,
`which.wav`, `done.wav`), played with `pw-play` / `paplay` / `aplay` / `afplay`. They were generated
with [magpie-tts.cpp](https://github.com/mudler/magpie-tts.cpp) at commit `3008ff7` and NVIDIA's Magpie TTS
Multilingual 357M (`magpie-tts-multilingual-357m-q8_0.gguf`, `--lang en --speaker Aria --seed 42`), then trimmed at
-45 dBFS, faded and peak-normalized to -3 dBFS. If a WAV is missing, macOS `say` stands in; elsewhere the panel shows
in red which lines can't be spoken, and every `robot_say` event logs `spoken: false`. A question the robot couldn't speak stops the trial as unplanned (an
answer to a question nobody heard isn't data); `--no-voice` runs silent on purpose (development, or the
experimenter reads the questions) and is logged. Trim the silence at the end of each WAV: reaction times are
measured from the end of playback. `--lang` only switches speech recognition; the recordings stay as recorded.

**Spoken answers.** The panel listens on the default microphone (`--mic N` picks another, `--lang en|hu`,
`--no-speech` for buttons only). It is muted while the robot speaks, and it records only while a session runs:
every transcript is logged with its audio. An answer that clearly matches what the robot asked ("yes",
"nope", "no, it's blue", "igen", "kék", …) and began after the question ended answers it. Anything unclear goes
to the experimenter's buttons: hedges ("I don't know", "nem tudom", "maybe"), negated words ("not red"),
"yes" with a different colour, speech that began during the question. Switch *auto-answer* off to confirm
every recognised answer by hand.

`rt_s` runs from the end of the question to the **start of the participant's speech** (the first 32 ms VAD
frame judged to be speech, backdated over the quieter frames before it; the saved WAV with `t_audio` lets you
refine it offline). When the experimenter clicks the answer, `rt_s` still comes from the participant's speech
if there was a transcribed utterance after the question; otherwise the log has `rt_s: null` and only
`rt_click_s` (`rt_from` says which). The speech engine runs in its own process: if it crashes or the
microphone goes quiet, the panel says so and the buttons keep working. The first start on a new machine
compiles GPU shaders (a few minutes, cached afterwards). Check the microphone with
`venv/bin/python speech.py --test`.

**Watching the arm** (optional): open the container desktop at <http://localhost:6080>. If it's black, the
desktop's screen lock is on. Turn it off and start RViz as root, so it sees the same ROS data as the nodes:

```bash
docker exec -u ubuntu robot-arm bash -c 'pkill -f "[m]ate-screensaver"; export $(dbus-launch | head -1); gsettings set org.mate.screensaver lock-enabled false; gsettings set org.mate.screensaver idle-activation-enabled false'
docker exec -u ubuntu -e DISPLAY=:1 robot-arm xhost +local:
docker exec -d -e DISPLAY=:1 robot-arm bash -c 'source /opt/ros/humble/setup.bash && source /opt/omx_ws/install/setup.bash && rviz2 -d /opt/omx_ws/src/open_manipulator/open_manipulator_x_bringup/rviz/open_manipulator_x.rviz'
```

## 3. The experiment files

- `participants.csv`: each participant's conditions in running order (`--block 2` = their second one).
- `scenarios/<condition>.yaml`: the slot order (the same in every condition) and which trials are `mistake`
  (with `put_to`) or `ask`. Unlisted trials are `correct`. **The trial numbers in there are placeholders.**
- `scenarios/smoke.yaml` is three pieces for a first test and isn't part of the experiment.
- `layouts/synthetic.yaml` (`--vision synthetic`) and `layouts/lab.yaml` (`--vision cameras`, written by
  `lab_layout.py`): piece slots and zone spots in table mm, plus the robot frame file. On start the runner checks that the arm reaches every slot and spot.
- `layouts/*.yaml`: on start the runner also checks that the arm travels between every slot, spot, home and
  show clear of the pieces, that zone spots are ≥ 40 mm apart, and that each zone has room for the worst
  case (an asked participant may name any colour).
- `logs/<participant>_<condition>.jsonl`: one event per line, each with the run id and attempt
  (`session_start` with the run settings, `trial_start`, `vision`, `arm_cmd`, `spot` (zone spot reserved /
  released), `robot_say` with `spoken`, `participant_answer` with `rt_s` / `rt_from` / `source`, `speech`
  (every transcript), `unplanned`, `operator_override`, `stop` / `stop_confirm` / `resume`, `trial_end`, …). Camera images and
  speech audio go to `logs/<participant>_<condition>/<run>/`, so a rerun never overwrites them. `logs/` is
  gitignored: it's participant data.
- If the runner quits or crashes mid-block, starting it again with the same participant and block finds the
  unfinished session and offers **Resume** at the interrupted trial, with the zone spots rebuilt from the log.

If something unplanned happens (piece not in its slot, arm error, failed check after placing), the trial stops
and the panel asks the experimenter to **retry / skip / abort**, or **accept** when the arm did place the piece
but the camera missed it. A retry after a confirmed place only goes home and looks again; while a piece is in
the gripper the panel offers **open gripper** (hold the piece). A skip logs how far the trial got (`step`,
`moving`), so you can tell what the participant saw. The robot never asks an unscripted question,
because that would contaminate the conditions. **STOP** halts the arm (and the robot's voice) immediately;
**Resume** asks the same retry / skip / abort about the interrupted trial and carries on with the session.

## 4. In the lab (real arm, real cameras)

Everything runs on the lab PC: the arm, the cameras, the runner and the panel. **[`LAB_GUIDE.md`](LAB_GUIDE.md) is the
step-by-step for a first session.** `lab.sh` wraps the commands: `./lab.sh setup` once, `./lab.sh run P07` for a
whole session (it starts the ROS side, waits until the arm has woken up to its home pose, then runs the experiment),
`./lab.sh arm` for the ROS side alone, `./lab.sh cmd '{"op": "wake"}'` to send the arm one command,
`./lab.sh python <script>` for our scripts (it keeps ROS's Python 3.10 packages out of our newer Python).
ROS stays on this machine (`ROS_LOCALHOST_ONLY=1`) and rosbridge listens on 127.0.0.1 only, so nobody else on the lab
network can reach or drive the arm, and our commands can't reach another group's. The panel is on 127.0.0.1 too.

`./lab.sh python lab_check.py` reports what's ready and what isn't. `--hover` tests camera-to-arm: the fingertips
stop above each piece the cameras see. `runner.py ... --air` is a full dry run: slow, fingertips about 45 mm over the
table, no piece moves, logged to its own `*_air.jsonl`.

If the link to rosbridge drops, STOP can't reach the arm: the panel says so in red, and the stop is logged with
`sent: false`. Keep the torque-off / power switch in reach.

### Calibrate before any participant, in this order

1. **Arm dimensions.** `ros_ws/src/arm_node/arm_node/kinematics.py` holds the link lengths of the stock
   OpenMANIPULATOR-X. A differently sized (e.g. 3D-printed) arm needs its own lengths there, measured
   joint axis to joint axis, and `TOOL` measured from joint 4 to the fingertips. Rerun the kinematics
   self-test afterwards.
   Picks go straight down up to ~210 mm from the base; further out the gripper leans out by the least angle that
   works, up to `MAX_TILT` (30°), which reaches ~300 mm. Auto places only straight down (`straight_down`), so its
   zone spots stay within ~210 mm: a tilted descent could clip the piece next to the spot.
2. **Cameras + table pose.** `./lab.sh python calib_app.py`, Calibration tab: first **Capture view** with the
   checkerboard (9 × 6 inner corners) held at different angles, 6 or more per camera, so each lens is fitted with
   its distortion; views both cameras see fit the stereo geometry too. Then lay the board flat on the table, seen
   by both cameras, and press **Capture table**: that defines the table frame every position is measured in. Once
   that's done, don't move the cameras or the table.
3. **Colours.** Check the detection tab under the lab lights. Tune the thresholds under *Sensitivity* if a colour
   is missed or a piece is seen twice, then Save (`calib_data/detection.json`, which the runner reads).
4. **Table → robot.** `./lab.sh python robot_frame.py`: close the gripper and touch the
   fingertips to 4-6 known table points spread over the work area (torque off, move by hand). Then
   `--check` on new points: accept if every error is < 5 mm. Redo after re-capturing the table pose. Each
   pick / place then carries the table's height at that spot, so a slightly tilted table is fine. The arm
   goes down and up in 5 mm IK steps (truly vertical), so 40 mm between pieces leaves room for the fingers;
   measure the open fingers on the real gripper and raise `SPACING_MM` in `runner.py` if they need more.
5. **Layout.** `./lab.sh python lab_layout.py` writes `layouts/lab.yaml`; `--view` draws it on the cameras so
   you can place the pieces. The runner refuses a layout with a spot the arm can't reach.
6. **Microphone and voice.** Place the microphone near the participant, away from the arm's motors and the
   speaker. `./lab.sh python speech.py --test --lang <participant's language>`: the level should move when
   someone talks, and yes / no / the colours should come out right. Listen to the six WAVs (see section 2).
7. **Dry runs.** 50 pick-and-place moves with no unplanned errors (tune `EMPTY_MARGIN` in `arm_node.py`
   if a good grasp is reported as "closed on nothing"), then a pilot of every condition.
   Check the log and timing.

Safety: keep a torque-off / power switch in reach, and keep speeds low (`MAX_SPEED` in `arm_node.py`).

## Arm commands (`/arm/cmd`)

`arm_node` takes one JSON command at a time on `/arm/cmd` (std_msgs/String) and answers on `/arm/status` with
`{"id": 7, "state": "started" | "done" | "failed", "reason": "..."}`. Try one with `./lab.sh cmd '{"op": "home"}'`.

`{"id": 7, "op": "pick", "x": 120, "y": -40, "z": 0}`: x, y in the robot base frame (link1), mm; z is the table
surface height there, required for pick / place / hover.

| op | fields | what it does |
|---|---|---|
| `pick`, `place` | x, y, z | over the spot, straight down (or leaning out, see `kinematics.py`), grip / let go, back up |
| `hover` | x, y, z | fingertips to the approach height over (x, y), slowly, and stay there |
| `show`, `home` | | carry to the participant (question pose) / to home |
| `open`, `close` | | the gripper |
| `jog` | joint (1-4), delta (rad) | keyboard control; refused past a joint limit, into the table or into the arm |
| `wake` | | slowly up to home from wherever the arm lies, never lower; can sweep sideways |
| `rest` | q (4 angles), torque_off | slowly home, then down to a saved rest pose; torque_off then lets go (fails on the fake arm). Can sweep the table: clear it |
| `torque_on` | | after a torque off: hold where the limp arm lies, torque on, check nothing jumped, wake. The arm must lie still |
| `stop` | | cancel the running motion |

Any command takes `"air": true` for a dry run: slow, and pick / place stop `AIR_MM` above the piece.

A command arriving while another runs fails with `busy`. `stop` answers `done` only once the cancel is
confirmed. A `failed` stop means the arm may still be moving: use the power switch. Every controller answer is
timed out (goal 5 s, arm result trajectory + 5 s, gripper 5 s, cancel 2 s), so a USB dropout fails the command
instead of hanging, and nothing moves again until that goal is confirmed cancelled.
