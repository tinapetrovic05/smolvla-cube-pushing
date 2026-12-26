# Instruction-Conditioned Cube Pushing with SmolVLA on a FANUC CRX-10iA

A Vision-Language-Action (VLA) policy that drives a real FANUC CRX-10iA collaborative arm to push a
red cube into the cell named in a natural-language instruction, `"push the red cube to the red cell"`
or `"push the red cube to the blue cell"`, using a single RGB image from a Zivid camera.

<p align="center">
  <img src="media/policy_demo.gif" width="288" alt="The trained policy pushing the red cube into the red cell">
  &nbsp;
  <img src="media/policy_demo_2.gif" width="288" alt="The trained policy pushing the cube from further away into the red cell">
  <br>
  <em>The best model, <code>simreal2</code>, on the real robot. Left: 1.5× speed
  (<a href="media/policy_demo.mp4">MP4</a>). Right: a longer push, 2× speed
  (<a href="media/policy_demo_2.mp4">MP4</a>).</em>
</p>

- **Model:** SmolVLA (about 450M parameters), fine-tuned from `lerobot/smolvla_base` on one consumer GPU (RTX 4070, 12 GB).
- **Data:** about 250 real episodes recorded by phone teleoperation, plus about 700 episodes generated automatically in NVIDIA Isaac Sim.
- **Result:** co-training on real and simulated data raised success on the red-cell task from 50.0% to 74.1%, and made the policy use the camera image instead of replaying a memorized path.

The full technical write-up is in [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md).

## Contents

- [How it works](#how-it-works)
- [The model](#the-model)
- [The task](#the-task)
- [How the dataset was built](#how-the-dataset-was-built)
- [Results](#results)
- [What the model learned](#what-the-model-learned)
- [Repository structure](#repository-structure)
- [Running the project](#running-the-project)
- [Acknowledgements](#acknowledgements)
- [Credits and license](#credits-and-license)

## How it works

```mermaid
flowchart LR
    A["Phone teleoperation<br/>on the real robot"] --> C["Raw episodes<br/>image + state, 10 Hz"]
    B["Scripted demonstrations<br/>in Isaac Sim"] --> C
    C --> D["LeRobotDataset"]
    D --> E["Fine-tuned SmolVLA"]
    E --> F["Policy server"]
    F <-->|localhost socket| G["Robot client<br/>Zivid camera + ROS 2"]
```

Demonstrations come from two sources, the real robot and a simulated copy of the work cell, and are
saved in the same format. They are converted into one dataset, SmolVLA is fine-tuned on it, and the
trained model then controls the robot: on every step the robot client sends the camera image, the arm's
state and the instruction, and receives the next joint targets.

## The model

[SmolVLA](https://arxiv.org/abs/2506.01844) is a compact open VLA model built on a small
vision-language model with an action expert. It was chosen for three reasons:

1. **Capability per parameter.** It is the smallest of the models considered, and its authors report
   performance comparable to VLA models an order of magnitude larger, such as π0.
2. **Hardware budget.** It is designed to be trained on a single GPU, which a multi-billion-parameter
   model would not allow on the available hardware.
3. **Low observation rates.** Joint states arrive at about 12.5 Hz and camera frames more slowly.
   SmolVLA predicts a whole chunk of actions at once, so the robot does not have to wait for a new
   observation before every step.

| Input / output | Content |
|---|---|
| Image | One Zivid 2D RGB frame (`observation.images.camera1`) |
| State | 9 values: 6 joint angles, plus tool X, Y and rotation about Z |
| Language | The task instruction |
| Action | Target joint angles (6 per step), predicted as a chunk of future steps |

Training and inference use the [LeRobot](https://github.com/huggingface/lerobot) framework.

## The task

The task is planar pushing, not grasping. The tool is held at a constant height with a fixed,
downward-facing orientation, so only its X and Y positions change. A custom 3D-printed fork-shaped
attachment ([`hardware/`](hardware/)) pushes the cube. Two cells, red and blue, lie on the table, and the
instruction decides which one is the target.

## How the dataset was built

<p align="center">
  <img src="media/teleop_data_collection.gif" width="400" alt="Recording a demonstration by phone teleoperation">
  <br>
  <em>Recording demonstrations by phone teleoperation (1.25× speed). <a href="media/teleop_data_collection.mp4">MP4</a></em>
</p>

**Real demonstrations.** There was no leader arm, so the robot was driven from a phone with a modified
version of [SpesRobotics/teleop](https://github.com/SpesRobotics/teleop). Two changes made the
demonstrations usable:

- **Planar locks.** Just before each pose is sent to the robot, its Z height and orientation are
  overwritten with fixed values, so the operator controls only the motion in the table plane.
- **A 10 Hz command gate.** The phone sends poses faster than the arm can follow. Without a limit, the
  robot jumped to the latest target instead of following the motion. A new command is now sent only
  after at least 0.1 s.

Episodes were recorded at 10 Hz. A background ROS thread keeps the latest joint state and tool pose,
and the main loop takes a snapshot of both together with a Zivid frame, saving a PNG image and one CSV
row per step.

<p align="center">
  <img src="media/camera_frame_1.jpg" width="360" alt="Zivid camera frame from a recorded episode">
  &nbsp;
  <img src="media/camera_frame_2.jpg" width="360" alt="Another Zivid camera frame from a recorded episode">
  <br>
  <em>What the robot sees: Zivid camera frames from recorded episodes. Each frame is stored together with
  the joint angles and the instruction, and this is what the model receives.</em>
</p>

Recording was done in phases, each adding one kind of variation:

| Phase | What was added | Why |
|---|---|---|
| 1 | Three starting cube positions, both cell layouts | Baseline |
| 2 | Random positions around those points, red and blue cells swapped | Break the link between cell colour and position |
| 3 | Extra blue-cell episodes | Better separation of the two instructions |
| 4 | Different starting poses of the arm | Recovery behaviour |
| 5 | No cube on the table | Force the policy to check the camera |
| 6 | A green cube on the table | Tell colours apart |
| 7 | Cube on the wrong cell, or already on the target | Edge cases |

**Simulated demonstrations.** The work cell was recreated in NVIDIA Isaac Sim 6.1 to mimic the look of
the real scene as closely as possible: the arm with the fork attachment, the red cube and the two cells
on a light table. A scripted controller generated demonstrations automatically. Physics ran at 60 Hz and
was recorded at 10 Hz in the same format as the real data. The episodes vary the arm's starting pose,
swap the cell layout in 30% of episodes and use both instructions equally often. A recovery variant
places the cube next to the tool, so the robot has to reach back for it.

<p align="center">
  <img src="media/real_camera_playback.gif" width="340" alt="Recorded real episodes from the camera's point of view">
  &nbsp;
  <img src="media/sim_camera_view.gif" width="340" alt="Generated episodes from the simulated camera">
  <br>
  <em>Episodes from the camera's point of view, filmed from the screen: real (left,
  <a href="media/real_camera_playback.mp4">MP4</a>) and simulated (right,
  <a href="media/sim_camera_view.mp4">MP4</a>).</em>
</p>

**Conversion.** [`training/faza2_convert.py`](training/faza2_convert.py) turns the raw episodes into a
LeRobotDataset. The action at each step is the joint state at the next step. The idle start of every
episode is trimmed, but the still end is kept, so the policy learns to stop on the target.

## Results

Success means the cube ends fully inside the target cell. Special cases are excluded.

| Model | Training data | Red cell | Blue cell |
|---|---|---|---|
| 60ep | 60 real | 10.7% (3/28) | — |
| 130ep | 130 real | 35.7% (10/28) | — |
| 180ep | 180 real | 50.0% (14/28) | 50.0% (14/28) |
| **simreal2** (co-trained) | ~700 sim + ~250 real | **74.1% (43/58)** | **63.8% (37/58)** |

## What the model learned

The clips at the top show `simreal2`, the model co-trained on real and simulated data. It moves to the
cube, gets behind it, pushes it across the table into the red cell and then holds still on the target.
In the right-hand clip the cube starts further away, so the push is longer.

**Why the earlier models failed.** In the real demonstrations, the path to each cell is almost the same
every time. The first policy, trained on 60 real episodes, found a shortcut: replaying that path keeps the
training loss low, so it drove straight to the correct cell, often without touching the cube. Going to the
right cell is a simple, low-dimensional behaviour that is easy to learn. Seeing the cube is the hard part.

**Why co-training helped.** The simulated episodes start from many different poses and include reaching
back for a missed cube. A single memorized path cannot explain those demonstrations, so the policy has to
use the image to find the cube. The co-trained model became reactive: when the cube is moved during an
episode, it follows it. The real-only models did not.

**What is still weak.** Recognising the cube is where the gap between simulation and reality is largest,
because the cube looks different in each. The blue-cell task also remains harder (63.8%). The
documentation discusses what to try next, including a 3D scan of the real cube for the simulator.

## Repository structure

```
.
├── README.md
├── LICENSE
├── .gitignore
├── docs/
│   └── DOCUMENTATION.md                 # full technical write-up
├── media/                               # images and clips used in this README
│   ├── policy_demo.gif / .mp4
│   ├── policy_demo_2.gif / .mp4
│   ├── teleop_data_collection.gif / .mp4
│   ├── camera_frame_1.jpg
│   ├── camera_frame_2.jpg
│   ├── real_camera_playback.gif / .mp4
│   └── sim_camera_view.gif / .mp4
├── requirements/
│   ├── conda-lerobot.txt                # Python 3.13: LeRobot + PyTorch (CUDA)
│   └── zivid-rollout.txt                # Python 3.10: ROS 2 + Zivid
├── hardware/                            # fork-shaped pushing attachment
│   ├── viljuska.FCStd                   # fork (FreeCAD)
│   ├── viljuska.stl                     # fork (STL)
│   ├── zupci.FCStd                      # prongs (FreeCAD)
│   └── zupci.stl                        # prongs (STL)
├── real_robot/                          # runs in the Python 3.10 venv
│   ├── preset_2d.yml                    # Zivid 2D preset, loaded from this folder
│   ├── zivid_capture_test.py            # camera check and capture timing
│   ├── dry_run_logger.py                # measures ROS stream rates before recording
│   ├── probe_state_real.py              # prints the state the model receives
│   ├── faza1_recorder.py                # records raw episodes (PNG + CSV)
│   ├── faza3_rollout_ik.py              # runs the policy on the robot (main)
│   └── faza3_rollout.py                 # simpler rollout without the IK lock
├── simulation/                          # runs with Isaac Sim's Python
│   ├── convert_stl.py                   # converts the attachment mesh to USD
│   ├── scene_skeleton.py                # scene and scripted controller, no recording
│   ├── faza1_recorder_sim.py            # records simulated episodes
│   ├── faza1_recorder_recovery_sim.py   # recovery episodes (cube near the tool)
│   ├── faza1_recorder_further_pad.py    # episodes with the cube in the far area
│   └── rollout_sim.py                   # runs the policy in simulation
└── training/                            # runs in the Python 3.13 conda env
    ├── faza2_convert.py                 # raw episodes -> LeRobotDataset
    └── policy_server.py                 # serves the trained model over localhost
```

## Running the project

The pipeline has four stages, each a script in this repository:

1. **Record** demonstrations on the real robot (`real_robot/faza1_recorder.py`) and in simulation
   (`simulation/faza1_recorder_sim.py` and its variants).
2. **Convert** them into a LeRobotDataset (`training/faza2_convert.py`).
3. **Train** SmolVLA with LeRobot's `lerobot-train`, starting from `lerobot/smolvla_base`.
4. **Deploy:** the model runs in `training/policy_server.py`, and `real_robot/faza3_rollout_ik.py` connects
   it to the robot and the camera. `simulation/rollout_sim.py` does the same in Isaac Sim.

ROS 2 Humble needs Python 3.10, while LeRobot needs Python 3.12 or newer, so the project uses two
environments that talk over a localhost socket. Setup and the exact commands for every stage are in
[docs/DOCUMENTATION.md](docs/DOCUMENTATION.md#appendix-running-the-pipeline). The dataset and trained
checkpoints are not published yet.

## Acknowledgements

- [SmolVLA](https://arxiv.org/abs/2506.01844) and the [LeRobot](https://github.com/huggingface/lerobot) ecosystem
- [SpesRobotics/teleop](https://github.com/SpesRobotics/teleop), used in a [modified fork](https://github.com/Robot-learning-research-team/teleop) with planar locks and a 10 Hz command gate
- FANUC ROS 2 control through the UofI-CDACS EtherNet/IP driver and MoveIt 2
- [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim)

## Credits and license

A joint project by Tina Petrović and Aleksandar Radulović. The code is unchanged from the original
repository, [Robot-learning-research-team/VLA-project](https://github.com/Robot-learning-research-team/VLA-project);
the folder layout and documentation were reorganized here.

Released under the MIT License; see [LICENSE](LICENSE).
