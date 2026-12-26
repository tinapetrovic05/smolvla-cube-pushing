# Learning Instruction-Conditioned Cube Pushing with SmolVLA

**What the model learns, what gets in its way, and what to watch for**

This document is the technical write-up of the project: why the model was chosen, how the data was
built, how the policy is trained and deployed, what each training run produced and what the runs show
about how this class of model learns. It is adapted from the project report, which was written in
Serbian.

## Contents

1. [Summary](#1-summary)
2. [Why SmolVLA](#2-why-smolvla)
3. [Robot and task](#3-robot-and-task)
4. [Synchronizing the camera and the joints](#4-synchronizing-the-camera-and-the-joints)
5. [Collecting the dataset](#5-collecting-the-dataset)
6. [Training](#6-training)
7. [Deployment on the robot](#7-deployment-on-the-robot)
8. [Evaluation and results](#8-evaluation-and-results)
9. [Discussion: how the model learns](#9-discussion-how-the-model-learns)
10. [Lessons and recommendations](#10-lessons-and-recommendations)
11. [Future work](#11-future-work)
12. [Conclusion](#12-conclusion)
13. [References](#13-references)
- [Appendix: running the pipeline](#appendix-running-the-pipeline)

## 1. Summary

The project builds a Vision-Language-Action (VLA) policy for a simple but instructive manipulation task:
a FANUC CRX collaborative arm pushes a red cube to the cell chosen by a natural-language instruction,
`"push the red cube to the red cell"` or `"push the red cube to the blue cell"`.

SmolVLA [1] was chosen because, at about 450M parameters, it offered the best balance between capability
and the available hardware, and because it generates a whole chunk of actions at once, which suits the
low observation rates of this setup. Demonstrations were collected in two ways: by phone teleoperation with
the tool constrained to a plane, and by automatically generated episodes in a recreation of the work cell in
Isaac Sim [4].

This is not a claim of a state-of-the-art result. It is an empirical account of how the model learns in
this setting. The central finding is an asymmetry: spatial behaviour, such as going to the correct cell,
transfers and is learned easily, while the fine visual recognition of the cube itself is fragile. A policy
trained on a small, structured real dataset tends to replay a memorized path to the cell without ever
engaging the cube. Co-training on real and simulated data reduced this: the best model reached 74.1% success
on the red-cell task and 63.8% on the blue-cell task, compared with 50.0% for the best real-only model, and
became reactive to the cube being moved during an episode.

The document also covers the role of simulated data, dataset balance, spurious correlations between
position and colour, action magnitude, and how to tell real model failures from artefacts of the
execution loop.

**Contributions.**

- A practical data-collection pipeline that combines teleoperation and simulation for a collaborative arm
  without a leader arm or digital twin, using phone teleoperation with planar constraints.
- A phased dataset design with an explicit evaluation protocol over regions of the work area
  (Sections 5 and 8).
- Empirical findings on the sim-to-real asymmetry between spatial and visual behaviour, the
  memorized-path and spurious-correlation failure mode, dataset balance, and how to separate model failures
  from execution-loop artefacts (Section 9).

## 2. Why SmolVLA

VLA models adapt pretrained vision-language models into policies that map an image and an instruction
to robot actions [1, 2]. In principle one model can carry out different instructions in the same scene
without task-specific engineering. The usual cost is size: most VLA models have billions of parameters,
which makes them expensive to train and hard to deploy on modest hardware. Three concrete reasons led to
SmolVLA.

**Capability per parameter.** SmolVLA has the fewest parameters of the models considered (about 450M), and
its authors report performance comparable to VLA models an order of magnitude larger. π0 [2] was considered
explicitly among the larger alternatives. For this task, the difference in capability did not justify the
difference in cost.

**Hardware budget.** The available hardware, a single NVIDIA RTX 4070 with 12 GB of memory, could not train
or run a multi-billion-parameter model with a usable batch size. SmolVLA is designed to be trained on one GPU
and deployed on consumer hardware, so it was the best compromise rather than a forced concession.

**Real-time execution at low observation rates.** Observations do not arrive quickly here. Joint states are
available at about 12.5 Hz, and a Zivid 2D capture takes about 45–55 ms. A policy that predicts only the next
action would have to wait for a new observation between steps, stopping the robot each time. SmolVLA instead
predicts a chunk of actions, so the robot keeps executing between observations. Its authors also provide
asynchronous inference, which runs the next prediction while the current chunk executes, so the effective
control rate is no longer limited by the slow observation streams [1]. The current deployment uses the
simpler synchronous form of chunking (Section 7).

A softer argument is the match with the task: SmolVLA was demonstrated on colour-conditioned cube manipulation
("put the red ..."), the same family of tasks, which gave some confidence that it was a reasonable starting
point.

## 3. Robot and task

**Robot.** A FANUC CRX-10iA, a 6-degree-of-freedom collaborative arm, with an R-30iB Mini Plus controller. It
is controlled from ROS 2 through the UofI-CDACS EtherNet/IP driver and MoveIt 2.

**Teleoperation.** There was no leader arm or digital twin for teleoperation, so demonstrations were recorded
from a phone: the operator moves the phone, and its pose drives the pose of the tool tip through the
SpesRobotics teleop package [3].

**Perception.** A Zivid 2+ structured-light camera provides the visual observation. Only its 2D RGB capture
is used.

**End-effector.** A custom 3D-printed fork-shaped attachment pushes the cube. Its FreeCAD and STL files are in
`hardware/`.

**Manipulation mode.** The task is planar pushing, not pick-and-place. The tool tip is held at a constant
height above the table and its orientation is fixed pointing down, so the operator effectively controls only
the motion in the plane. The constraint is enforced in the teleoperation layer (Section 5.1).

**Tasks.** One red cube and two candidate cells; the instruction selects the target:

- `push the red cube to the red cell`
- `push the red cube to the blue cell`

A later extension will add cubes and cells of more colours, so that the policy has to ground the colour word in
the instruction instead of relying on a fixed layout. A green cube already appears in the dataset (Section 5.1).

## 4. Synchronizing the camera and the joints

SmolVLA consumes aligned (image, state, action) tuples. The camera and the joint states arrive at different
and uneven rates, so they must be aligned before an episode is built. A misalignment here shows up later as a
policy reacting to an outdated image.

**Measuring the streams first.** `real_robot/dry_run_logger.py` records nothing and does not command the
robot. It measures the actual rates of `/joint_states`, `/fb_c_pos` (the tool pose from the controller) and
the teleoperation commands. It then runs a fixed 10 Hz clock, the same mechanism used for recording, and
measures how old the cached messages are at each tick. This showed whether images and states could be paired
reliably, and whether to log the teleoperation command directly or use the next state as the action.

**Recording loop.** `real_robot/faza1_recorder.py` spins ROS in a background thread that keeps the latest
joint state, tool pose and command in memory. The main loop runs at 10 Hz. On each tick it takes a snapshot of
those caches, then triggers a Zivid capture, which blocks for about 55 ms and therefore runs outside the ROS
thread, and writes the result. If the joint state is older than 1.5 recording periods when the image is taken,
the frame is counted as stale, and the stale count is reported at the end of the episode.

**Timestamps.** Each CSV row stores a timestamp for every stream (`t_img`, `t_js`, `t_cp`, `t_cmd`) next to the
joint angles, the Cartesian pose and the command, so the alignment can be checked after recording.

**Action definition.** During conversion (`training/faza2_convert.py`), the action at step *t* is the joint
state at step *t + 1* (state as action, in joint space), computed on the full episode before trimming. The
observation state has 9 values (6 joint angles plus tool X, Y and rotation about Z), and the action has 6 (the
target joint angles). The resulting dataset runs at 10 Hz.

<p align="center">
  <img src="../media/camera_frame_1.jpg" width="360" alt="Zivid camera frame from a recorded episode">
  &nbsp;
  <img src="../media/camera_frame_2.jpg" width="360" alt="Another Zivid camera frame from a recorded episode">
  <br>
  <em>Zivid camera frames from recorded episodes. Each frame is stored with the joint angles and the
  instruction; together they form one observation for the model.</em>
</p>

## 5. Collecting the dataset

Data was collected in two complementary ways: real teleoperation and simulation.

### 5.1 Teleoperation (real data)

**Why the degrees of freedom were locked.** The task lives in a plane. Letting the operator change the height
or orientation of the tool would add variation irrelevant to the task, make demonstrations inconsistent and
enlarge the action space the policy has to learn. Teleoperation was therefore limited to motion in the plane.

**How they were locked.** The teleop callback was modified so that, just before a pose is sent to the robot,
the locked components are overwritten. The Z translation is replaced with a fixed height in the base frame
(`--lock-z`: `pose[2,3] = z_lock_value`), and the rotation block is replaced with a fixed downward orientation
captured at start-up (`--lock-orientation`: `pose[:3,:3] = R_fixed`). The operator jogs the arm into a clean
downward pose before starting, and that orientation is held for the whole session.

**The real-time command problem.** The phone sends pose packets faster than the robot can physically carry out
the motion. Without any rate control, intermediate packets are effectively dropped and the robot jumps to the
latest target instead of following the continuous path given by the phone's gyroscope and accelerometer. The
demonstration then looks like a teleport to the end point rather than a smooth push.

**The fix.** A time gate was added to the callback: a new servo command is sent only when at least
`send_interval` has passed since the previous one (`current_time - last_send_time >= send_interval`), with
`send_interval = 0.10 s` (10 Hz). Packets that arrive in between are dropped, so the command rate matches what
the robot can execute and the resulting motion follows the operator's intended path. (The fix was first
described as a counter that blocks a new command until the previous one has been processed; in the code it is
implemented as this time gate.)

**Phased recording plan.** Real episodes were recorded in phases. Each phase adds one kind of variation and
ends at a dataset checkpoint that can be used to train a milestone model. Both instructions are used in every
phase unless noted otherwise.

| Phase | Cube variation | Cell layout | Episodes | Cumulative | Purpose |
|---|---|---|---|---|---|
| 1 | 5 episodes × 3 starting cube positions | 2 × 2 layouts | 60 | 60 | Baseline; robot rests at the end of the action |
| 2 | Random around the 3 positions (5/5/10) | 2 × 2 | 80 | 140 | Both instructions per layout, then red and blue swapped |
| 3 | 2/2/3 around the 3 positions | 2 × 2 | 14 | 154 | Extra episodes to better separate the blue cell |
| 4 | 2/3/10 around the positions; varied starting arm pose | No swap | 30 | 184 | Recovery demonstrations |
| 5 | No cube | No swap | 10 | 194 | Robot recognises that the cube is absent (uses the camera) |
| 6 | 6 episodes with a green cube | No swap | 6 | 200 | Colour discrimination: red in the instruction, green on the table |
| 7 | 4 episodes with the cube on the opposite cell; 4 with the cube already on the target | Mixed | 12 | 212 | Edge cases |
| 8 | Planned, not yet recorded | | | | |

Phases 1–7 add up to 212 real episodes. The final training mix (Section 5.3) contains about 250 real
episodes.

### 5.2 Simulation (Isaac Sim)

To improve generalization and expand the dataset cheaply, the robot's environment was recreated in Isaac Sim 6.1
as faithfully as possible, mimicking the look of the real scene: the CRX arm with the fork attachment, the red
cube, the two cells on a light table, and the camera. Demonstrations were then generated automatically by a scripted controller.

- **Rates.** Physics runs at 60 Hz and episodes are recorded at 10 Hz (one frame every 6 physics steps), in the
  same raw format as the real recorder, so both sources go through the same conversion.
- **Starting pose.** In the main recorder, 60% of episodes start from the nominal pose and 40% from a random
  position in the work area, with the height and orientation locked as on the real robot.
- **Layout and instruction.** The default cell layout is used in 70% of episodes and the swapped layout in 30%.
  Each instruction is used in half of the episodes.
- **Recovery episodes.** `simulation/faza1_recorder_recovery_sim.py` places the cube next to the tool, so the
  robot has to reach back for a cube it would otherwise miss.
- **Far-area episodes.** `simulation/faza1_recorder_further_pad.py` places the cube mostly in the far area of the
  table, where the cells are, and always in front of the tool.
- **Success check.** A simulated episode counts as successful when the cube ends within 5.5 cm of the centre of
  the target cell.

The value of the simulated data was not only quantity. It is far more diverse than the real teleoperation set:
it starts from many different poses and includes recovery behaviour. This diversity is what pushed the policy to
rely on the image rather than on memorized joint trajectories (Section 9).

<p align="center">
  <img src="../media/real_camera_playback.gif" width="340" alt="Recorded real episodes from the camera's point of view">
  &nbsp;
  <img src="../media/sim_camera_view.gif" width="340" alt="Generated episodes from the simulated camera">
  <br>
  <em>Episodes from the camera's point of view, filmed from the screen: real (left) and simulated (right).</em>
</p>

The simulation imitates the appearance of the real scene, but it is not identical to it: the real cube, for
example, has marked faces, while the simulated one is plain red. This visual gap,
especially in how the cube looks, is central to the results in Section 8.

### 5.3 Dataset composition

The final training mix is about 700 simulated and 250 real episodes, so simulation dominates (roughly 2.8 : 1).
This ratio is
treated as a design variable, not a given. Section 9 discusses whether the real episodes should be weighted up or
sampled more often so that the policy is not pulled toward the statistics of the simulation.

The dataset is converted to the LeRobotDataset format under the local name `promaja/fanuc_push`; it is not
published yet. During conversion, the idle start of
each episode (before the first motion) is trimmed, while the still end on the target is kept, so the model learns
to stop there. Images are stored as H.264 video by default, because LeRobot's default AV1 encoding often could not
be read back.

## 6. Training

All runs fine-tune SmolVLA from the `lerobot/smolvla_base` checkpoint with LeRobot, on a single NVIDIA
RTX 4070 (12 GB). The policy has one camera input, the Zivid 2D RGB image, which is renamed to
`observation.images.camera1` during training. Models were trained on growing amounts of real data, and a
co-training model mixes real and simulated data. A sim-only model was also trained and evaluated
qualitatively (Section 8.3).

## 7. Deployment on the robot

A hard version clash shapes the deployment: ROS 2 Humble's `rclpy` runs only on the system Python 3.10, while
LeRobot requires Python 3.12 or newer. Deployment therefore runs as two processes that talk over a localhost
socket.

**Policy server** (`training/policy_server.py`, conda). Loads SmolVLA once and answers requests over TCP. Each
message has a fixed-size header length and payload length, a JSON header and a binary payload. A `reset` request
starts a new episode; an `infer` request carries the image, the 9-value state, the instruction and the robot type,
and returns 6 joint targets with the inference time. Errors are returned as messages instead of crashing the
server.

The server uses the policy's built-in action queue. When the queue is empty, SmolVLA predicts a new chunk of
actions; each following request takes the next action from the queue, and the model runs again only when the
queue is empty. Between predictions, the chunk is executed without new observations being used.

**Robot client** (`real_robot/faza3_rollout_ik.py`, venv). On each 10 Hz tick it captures a Zivid frame, reads the
state, sends the observation to the server and applies the returned joint targets. To keep the tool in the plane,
the targets go through forward kinematics, the height and orientation are locked, and inverse kinematics produces
the joint command. An earlier version clamped the step size in joint space, which broke the Cartesian lock and let
the height drift. The current version limits speed in the Cartesian plane (`--max-xy-step`) before inverse
kinematics, sends the full IK result, and keeps only a loose joint safety cap to catch a catastrophic IK jump.

**Safety.** An independent height floor on the controller's tool pose (`--z-floor`, in millimetres), timeouts on
every reply, and holding position when a reply is late or the connection drops. The operator keeps a hand on the
emergency stop.

**Simulated rollout** (`simulation/rollout_sim.py`). Runs the same policy in Isaac Sim with the same protocol. This
separates model failures from sim-to-real failures: if a behaviour also fails in simulation, the problem is the
model, not the transfer.

## 8. Evaluation and results

### 8.1 Protocol

Each model is evaluated on a fixed set of configurations that cover the work area, and each attempt is scored as
success or failure with a note on the error. The configurations cover the regions to the right of the robot, front
left, centre and front right, the three initial positions (left, centre and right), and the special cases: no cube,
a green cube, the cube on the opposite cell and the cube already on the target cell.

A trial counts as a success when the cube ends fully inside the target cell. Special cases are excluded from the
success rates below. The red-cell task is the common basis across all models.

### 8.2 Results

| Model | Training data | Red cell | Blue cell |
|---|---|---|---|
| 60ep | 60 real | 10.7% (3/28) | — |
| 130ep | 130 real | 35.7% (10/28) | — |
| 180ep | 180 real | 50.0% (14/28) | 50.0% (14/28) |
| **simreal2** (co-trained) | ~700 sim + ~250 real | **74.1% (43/58)** | **63.8% (37/58)** |

### 8.3 Observations per model

**60 real episodes.** The policy failed to engage the cube in the tested positions. It drove along a memorized path
straight to the final cell without pushing, and sometimes without touching, the cube. At most it seemed to perceive
roughly whether the cube was on the left, on the right or in the centre, and it could tell the cells apart. This is
the first and clearest example of the failure mode analysed in Section 9.

**130 and 180 real episodes.** More real data raised the red-cell success rate from 10.7% to 35.7% and then to
50.0%, and the 180-episode model reached the same rate on the blue cell.

**Sim-only model.** Trained only on simulated episodes, the policy works in simulation, and on the real robot it
still goes to the correct cell: the mapping from instruction to side survives the transfer. It does not engage the
cube, most likely because it does not recognise it; the gap between simulation and reality hits the cube's
appearance hardest. Going to the cell is low-dimensional and survives; fine visual grounding does not.

**Co-trained model (`simreal2`).** Mixing real and simulated data gave the best results: 74.1% on the red cell and
63.8% on the blue cell. Its most important change is qualitative: it actively uses the image instead of replaying a
memorized trajectory, and it reacts when the cube is moved during an episode, a behaviour the real-only models did
not have.

## 9. Discussion: how the model learns

Several consistent lessons about how this model learns in this setting emerge across the runs. They are the
conclusions this project cares about most and are stated as hypotheses supported by what was observed.

**Spatial behaviour transfers; fine visual grounding does not.** The most striking observation is the asymmetry.
Going to the correct cell is low-dimensional and robust; it survives even pure sim-to-real transfer. Actually
perceiving and pushing the cube is where the policy breaks, and it is exactly where the gap between simulation and
reality is largest, because the cube looks different in each. In practice, effort on realism and data should be
concentrated on the object, not on the path to the cell.

**Memorized paths and spurious correlations.** With few, structured demonstrations, the policy can minimize the
loss by learning a fixed path to the cell position instead of perceiving and pushing the cube, which is exactly
what the first model did. A deeper risk is that the policy grounds the target in a learned layout, such as a
position that happens to correlate with colour, instead of in the instruction and the cube's colour. The recording
plan attacks this directly: swapping the red and blue cells (phase 2), varying the starting poses (phase 4), and
adding green-cube and edge-case episodes (phases 6–7) all push the policy toward grounding in colour and instruction
and away from a memorized path. The diverse simulated episodes did the same at a larger scale.

**Action magnitude: the near-identity trap.** If the per-frame step in the simulated data, ‖cmd − js‖, is much
smaller than in the real data, the policy can learn a near-identity mapping (mostly standing still). That looks good
in terms of loss but does little on the robot. This should be measured on both data sources before recording more.

**The jitter was an execution-loop artefact, not the policy.** Jitter seen in simulated rollouts came from the
execution loop, not from the model: the target was snapped and held for several physics steps with a very stiff
drive. Interpolating the target across the physics steps, which emulates what the real controller does between
commands, removed it, and there was no jitter on the real robot. The general lesson: before blaming the policy for a
pathology, rule out the execution loop.

**Dataset balance.** Simulation dominates the mix. A dominant, visually imperfect source can pull the policy toward
the statistics of the simulation, which is probably part of why the cube is still recognised less reliably on the
real robot. Weighting up or oversampling the real episodes is a lever worth testing.

## 10. Lessons and recommendations

For designing a VLA dataset and training loop for a task like this one:

- Spend realism and the data budget on the object, not on the path to the goal.
- Actively decorrelate the goal from fixed positions (swap layouts, vary starting poses), so the policy has to use
  the instruction and the colour.
- Add diverse and recovery demonstrations; they force the policy to look at the scene instead of replaying a path.
- Check action magnitudes across data sources to avoid the near-identity trap.
- Separate execution-loop artefacts from real model failures before changing the model or the data.
- Treat the simulated-to-real ratio as a tunable quantity, not a given, and consider oversampling the real data.

## 11. Future work

Planned extensions, to be introduced once the basic phases work reliably:

- **Unseen starting positions** as a held-out test set, for real generalization over position, once the seen
  positions pass about 80% success.
- **Continuous random positions:** the cube anywhere on the table instead of around three fixed points; the biggest
  jump in difficulty.
- **Multi-step tasks** in one episode (several pushes in a row), which changes both the instruction and the
  per-step definition of success.
- **Denser scenes** with more distractors, for stronger discrimination by colour and shape.
- **Robustness to lighting and camera changes,** through several recording conditions or augmentation during
  training.
- **More recovery demonstrations:** deliberately cause small errors and correct them, so the policy learns
  closed-loop recovery.
- **Richer language:** synonyms for colours and cells, for stronger language grounding.
- **New cubes** of other sizes and textures, to test pushing by function rather than by exact appearance.

Two fallback directions remain if co-training is not enough to recognise the cube reliably: 3D-scan the real cube
and use the scan in the simulator to close the gap on the object, or train on real data only after removing many
generic episodes so the policy generalizes better. Optional domain randomization (cube hue, dome light, camera
offset, textures) fits with either.

## 12. Conclusion

An instruction-conditioned cube-pushing policy was built with SmolVLA on a FANUC CRX arm, using phone
teleoperation with planar constraints and a recreation of the work cell in Isaac Sim. The clearest lesson is
that the easier part, going to the correct cell, is learned and transfers, while the harder part, actually
grounding and pushing the cube, is fragile; this is where both the sim-to-real gap and the memorized-path
failure mode concentrate.

More real data helped steadily, raising success on the red cell from 10.7% to 50.0%. The largest gain came
from co-training on real and diverse simulated data: `simreal2` reached 74.1% on the red cell and 63.8% on the
blue cell, and it is the only model that reacts when the cube is moved during an episode. The effect of each
individual recording phase (recovery, no-cube, green-cube and edge-case episodes) was not measured separately.
The recommended way to train for a task like this is to co-train on real and diverse simulated demonstrations
and to spend realism on the object being manipulated.

## 13. References

1. M. Shukor, D. Aubakirova, F. Capuano, P. Kooijmans, S. Palma, A. Zouitine, M. Aractingi, C. Pascal, M. Russi,
   A. Marafioti, S. Alibert, M. Cord, T. Wolf, R. Cadene. *SmolVLA: A Vision-Language-Action Model for Affordable
   and Efficient Robotics.* arXiv:2506.01844, 2025. https://arxiv.org/abs/2506.01844
2. K. Black et al. *π0: A Vision-Language-Action Flow Model for General Robot Control.* Physical Intelligence,
   arXiv:2410.24164, 2024. https://arxiv.org/abs/2410.24164
3. SpesRobotics. *teleop* (phone teleoperation for ROS). https://github.com/SpesRobotics/teleop
4. NVIDIA. *Isaac Sim* (robotics simulation platform), version 6.1. https://developer.nvidia.com/isaac/sim

## Appendix: running the pipeline

ROS 2 Humble's `rclpy` needs Python 3.10, while LeRobot needs Python 3.12 or newer, so the project uses two
environments.

| Environment | Python | Used for |
|---|---|---|
| conda | 3.13 | Conversion, training, policy server |
| venv | 3.10 | Teleoperation, recording, robot client |

```bash
# venv (inherits rclpy from ROS 2 Humble)
python3 -m venv --system-site-packages ~/venvs/zivid
source ~/venvs/zivid/bin/activate
pip install -r requirements/zivid-rollout.txt

# conda
conda create -n lerobot python=3.13 && conda activate lerobot
pip install -r requirements/conda-lerobot.txt
# LeRobot is installed from source, as described in requirements/conda-lerobot.txt
```

Before working with the real robot, close Zivid Studio and make sure no other network interface uses the
robot's 192.168.10.x subnet.

**1. Record real episodes (venv).** Start the robot stack with MoveIt and the modified teleop package
([Robot-learning-research-team/teleop](https://github.com/Robot-learning-research-team/teleop)) with the planar
locks enabled, then:

```bash
python real_robot/faza1_recorder.py --task "push the red cube to the red cell"
# ENTER: start/stop an episode, x ENTER: discard it, q ENTER: quit
```

**2. Generate simulated episodes (Isaac Sim).** The scripts expect the Isaac Sim models of the robot and the
attachment, which are not part of this repository. Set their paths at the top of each script, then run it with
Isaac Sim's Python:

```bash
python simulation/faza1_recorder_sim.py
```

**3. Convert to a LeRobotDataset (conda).**

```bash
python training/faza2_convert.py --raw ~/vla_dataset_raw --out ~/vla_lerobot \
  --repo-id promaja/fanuc_push --overwrite
```

**4. Train SmolVLA (conda).**

```bash
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=promaja/fanuc_push \
  --dataset.root=$HOME/vla_lerobot \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir=outputs/train/fanuc_push_XXX \
  --rename_map='{"observation.images.zivid": "observation.images.camera1"}'
```

**5. Run the policy on the robot (two terminals).** Keep a hand on the emergency stop.

```bash
# terminal 1, conda: model server
python training/policy_server.py --ckpt outputs/train/fanuc_push_XXX/checkpoints/<step>/pretrained_model

# terminal 2, venv: robot client
python real_robot/faza3_rollout_ik.py --task "push the red cube to the red cell" \
  --group manipulator --ee-link tcp --base-frame base_link \
  --max-xy-step 0.025 --z-floor -112 --record-dir outputs/eval/model_XXX
```

To test a model in simulation instead, keep the server running and start `simulation/rollout_sim.py` with
Isaac Sim's Python.
