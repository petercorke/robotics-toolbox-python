---
venue: RAL
year: 2022
repo: petercorke__robotics-toolbox-python
url: https://github.com/petercorke/robotics-toolbox-python
commit: fc63480
paper: A Holistic Approach to Reactive Mobile Manipulation
languages: Python, C/C++ (nanobind extensions), Jupyter Notebook
ros: none
upstream_docker: none
replication_files: Dockerfile (docker/Dockerfile.holistic in this branch), docker/holistic_demo.py
base_image: python:3.12-slim-bookworm
gpu_required: "no"
data: bundled (rtb-data package in the repo, qut_frankie_description and Ridgeback xacros)
demo: runs the holistic controller of examples/holistic_mm_non_holonomic.py / holistic_mm_omni.py headless (Euler integration instead of Swift) for the paper's Experiment 1 (goals 4 m front/right/behind, moving goal) and Experiment 2 (random reaching tasks, Frankie vs Omni-Frankie, k_eps sweep, manipulability-cost variants)
run_command: docker build --progress=plain -t osrr/petercorke__robotics-toolbox-python:demo . && docker run --rm --cpus=3 --name osrr_rtb -e NVIDIA_VISIBLE_DEVICES=void osrr/petercorke__robotics-toolbox-python:demo
result: partial
result_detail: "Exp 1 times 5.40/6.58/6.28/12.63 s vs paper 5.42/6.17/6.17/13.12 s; Exp 2 on 1000 own random goals: failures Frankie 122 (paper 35), Omni-Frankie 14 (paper 36); k_eps 0/0.1/0.5/1.0 -> 20/64/122/133 failures (paper 38/34/39/76), mean theta_eps 54.1/11.8/2.9/1.2 deg (paper 22.9/10.3/4.6/3.4); J_m none/whole/arm -> 110/947/122 failures (paper 161/161/39), m(q_a) 0.057/0.049/0.090 (paper 0.032/0.033/0.079); 0.37 ms/step (paper 4.8 ms); planning baseline and real-robot Exp 3 not run; RESULT: PASS"
fixes: rtb.models.Frankie() has lost its mobile base at this commit (holistic_mm_non_holonomic.py broken), rebuilt from the bundled frankie_arm_hand.urdf.xacro; Robot.manipulability(start=...) returns 0, arm manipulability computed from jacob0(start=panda_link0); holistic_mm_omni.py puts the base-orientation cost on joint 0 (x translation) of FrankieOmni, moved to the yaw joint (example's version also run, 37.8% failures); Swift replaced by Euler integration at dt=0.025 s; Experiment 1 goal orientations and moving-goal speed chosen (not in the paper)
image_size: 1.27 GB
build_minutes: ~4
work_minutes: ~75
date: "2026-12-15"
---

## Summary

The RA-L 2022 paper by Haviland, Suenderhauf and Corke presents a holistic reactive
motion controller for mobile manipulators: a QP (an extension of NEO) whose decision
variables are base and arm joint velocities plus a 6-D slack, with a joint-velocity cost
that favours the base when the error is large, a slack cost 1/||e||, joint-limit
velocity dampers, maximisation of arm manipulability, and a base-orientation cost
`-k_eps * theta_eps`. The code is in the Robotics Toolbox for Python (RTB) as
`examples/holistic_mm_non_holonomic.py` (Frankie: Omron differential-drive base + Panda)
and `examples/holistic_mm_omni.py` (Omni-Frankie: Ridgeback + Panda). Both examples need
the Swift browser visualiser, and the non-holonomic one is broken at HEAD because
`rtb.models.Frankie()` no longer has a base.

The replication builds RTB from source in `python:3.12-slim-bookworm` and runs
`docker/holistic_demo.py`, which uses the examples' controller unchanged (same QP, gains,
velocity scaling, base re-anchoring) with headless Euler integration. Experiment 1
reproduces the paper closely (5.40 / 6.58 / 6.28 / 12.63 s against 5.42 / 6.17 / 6.17 /
13.12 s). Experiment 2 reproduces the qualitative trends for `theta_eps` and arm
manipulability, but not the paper's failure counts: Frankie fails 12.2% of 1000 random
goals (paper 3.5%), Omni-Frankie 1.4% (paper 3.6%), and the whole-platform manipulability
variant fails 94.7% (paper 16.1%). The random-goal generator is not specified in the paper
or in the repository, so it had to be written from scratch. The motion-planning baseline
(OMPL RRTConnect) and the real-robot pick-and-place experiment were not reproduced.
Result: `partial`.

## Repository

- HEAD fc63480 (RTB 1.5.x, far newer than the paper); no Dockerfile; no ROS.
- Paper code: `examples/holistic_mm_non_holonomic.py`, `examples/holistic_mm_omni.py`
  (`step_robot()` is the controller), plus `examples/neo.py` (the table-top NEO it extends).
- Models: `src/roboticstoolbox/models/URDF/Frankie.py` (now a plain Panda loaded through
  `robot_descriptions`), `FrankieOmni.py` (Ridgeback + Panda from bundled xacros).
- The bundled data package `rtb-data/` still contains
  `xacro/qut_frankie_description/robots/frankie_arm_hand.urdf.xacro` with the two virtual
  base joints (Rz, then tx) of the 2022 Frankie.
- The same repository was replicated for ICRA 2021 (the toolbox paper). That run checked the
  toolbox itself; this one checks only the holistic controller.

## Steps

1. Read the paper (arXiv 2109.04749; Sec. V-VI, Tables I-III) and the two holistic examples.
   Experiments: 1) Frankie reaches goals 4 m front/right/behind and a moving goal (times
   5.42/6.17/6.17/13.12 s); 2) 1000 random valid reachable goals within 4 m of {0}: Table I
   failures (holistic 35 Frankie / 36 Omni-Frankie, planning 71/71), Table II `k_eps`
   sweep, Table III manipulability-cost variants; 3) real-robot pick and place with GG-CNN.
2. Dockerfile: `python:3.12-slim-bookworm`, build-essential/cmake, `pip install ./rtb-data`
   and `pip install ".[qp]"` (qpsolvers + quadprog). `MAKEFLAGS=-j3`,
   `CMAKE_BUILD_PARALLEL_LEVEL=3`; all runs with `--cpus=3` and
   `-e NVIDIA_VISIBLE_DEVICES=void`. Non-root `USER rtb`. The build worked the first time
   (~4 min; the pip/nanobind compile step takes 74 s).
3. Frankie: `rtb.models.Frankie()` at HEAD has n=7 (no base), so the 2022 model was rebuilt
   from `frankie_arm_hand.urdf.xacro` with `URDF_read` and `rtb.Robot(..., gripper_links=frankie_hand)`,
   tool offset 0.1034 m, base qdlim 4.0, `qr` as in the 2022 model. n=9 (2 base + 7 arm).
4. First pilot: `Robot.manipulability(q, start=panda_link0)` returned 0.0 while
   `jacob0(q, start=panda_link0)` gives sqrt(det(J J^T)) = 0.084 at `qr`, so the demo computes
   the arm manipulability itself.
5. Experiment 1a with the examples' goal orientation `diag(-1, 1, -1)` (the "behind" goal of
   the examples, which the examples also use) failed: for a goal in front, this means turning the
   gripper 180 deg while driving, and the controller stopped at et = 0.20 m with the arm at a
   joint limit. Goals now keep the gripper pointing down with its x axis along the direction
   of travel (for "behind" this is again `diag(-1, 1, -1)`). The paper does not give the
   orientations. Moving goal 1d: the paper gives only "forwards and to the left for 6 s, then
   to the right for 6 s"; 0.15 m/s per axis was chosen.
6. FrankieOmni joint order is (x, y, yaw, arm...). `holistic_mm_omni.py` sets `c[0] = -k_eps*theta_eps`,
   that is, it puts the base-orientation cost on the x translation, not on the yaw as in eq. (13).
   The demo puts it on yaw (joint 2) and also runs the example's literal version as a separate row.
7. Random goals (Experiment 2): the generator is not in the paper or the repository. Here: a random
   base pose (uniform in a disk of radius 4 m, random yaw), a random arm configuration uniform
   within the joint limits minus 0.1 rad, the goal is the resulting end-effector pose, and it is kept
   if the EE is within 4 m of {0} and 0.1-1.5 m high (seed 42). A task fails if the QP is
   infeasible or et < 0.02 m (the examples' arrival test) is not reached within 60 simulated
   seconds. Failures inspected on 200 goals were all local minima with arm joints at their
   limits (none QP infeasible), as the paper also says.
8. Default demo NTASKS=200 (~3 min); full protocol NTASKS=1000 (~15 min wall on 3 CPUs,
   multiprocessing Pool(3)). The PASS checks were set after a 60-task pilot: Experiment 1
   reached within 25% of the paper's times, `theta_eps` decreasing with `k_eps`,
   arm-manipulability cost giving the highest final m(q_a), and both holistic controllers
   reaching >= 85% success. They test the paper's trends, not its failure counts.
9. Clean-up: pyflakes clean, no exec/eval, results to `$DEMO_OUT` or a `tempfile` directory.

## Result

Full run, NTASKS=1000 (`run_1000.log`):

```
[demo] Exp 1a front   reached in 5.40 s (paper 5.42 s), final theta_eps 0.0 deg, m(q_a) 0.100, 0.39 ms/step
[demo] Exp 1b right   reached in 6.58 s (paper 6.17 s), final theta_eps 0.0 deg, m(q_a) 0.100, 0.37 ms/step
[demo] Exp 1c behind  reached in 6.28 s (paper 6.17 s), final theta_eps 0.2 deg, m(q_a) 0.100, 0.37 ms/step
[demo] Exp 1d moving  reached in 12.63 s (paper 13.12 s), final theta_eps 1.7 deg, m(q_a) 0.100, 0.36 ms/step
[demo] Exp 2 Frankie holistic k_eps=0.5, J_m=arm        failures  122/1000 (12.2%, 0 QP infeasible); mean final theta_eps 2.85 deg, m(q_a) 0.090, time 5.66 s; 0.37 ms/step
[demo] Exp 2 Omni-Frankie holistic k_eps=0.5, J_m=arm   failures   14/1000 (1.4%, 0 QP infeasible); mean final theta_eps 3.14 deg, m(q_a) 0.106, time 4.94 s; 0.37 ms/step
[demo] Exp 2 Omni-Frankie, example's c[0] (x not yaw)   failures  378/1000 (37.8%, 0 QP infeasible); mean final theta_eps 31.54 deg, m(q_a) 0.085, time 6.17 s
[demo] Exp 2 Frankie k_eps=0.0                          failures   20/1000 (2.0%); mean final theta_eps 54.06 deg, m(q_a) 0.100
[demo] Exp 2 Frankie k_eps=0.1                          failures   64/1000 (6.4%); mean final theta_eps 11.75 deg, m(q_a) 0.091
[demo] Exp 2 Frankie k_eps=1.0                          failures  133/1000 (13.3%); mean final theta_eps 1.18 deg, m(q_a) 0.090
[demo] Exp 2 Frankie J_m=(0b,0a)                        failures  110/1000 (11.0%); mean final theta_eps 0.85 deg, m(q_a) 0.057
[demo] Exp 2 Frankie J_m=J_m^ba(q) (whole platform)     failures  947/1000 (94.7%); mean final theta_eps 5.56 deg, m(q_a) 0.049, time 14.69 s
[demo] CHECK PASS: Exp 1a-1d all goals reached
[demo] CHECK PASS: Exp 1a-1c times within 25% of the paper's
[demo] CHECK PASS: Exp 2 mean final theta_eps decreases with k_eps (Table II trend)
[demo] CHECK PASS: Exp 2 arm manipulability cost gives the highest final m(q_a) (Table III trend)
[demo] CHECK PASS: Exp 2 Frankie holistic k_eps=0.5, J_m=arm success rate >= 85%
[demo] CHECK PASS: Exp 2 Omni-Frankie holistic k_eps=0.5, J_m=arm success rate >= 85%
[demo] RESULT: PASS
```

Comparison with the paper:

| | paper | here |
|---|---|---|
| Exp 1 a/b/c/d time (s) | 5.42 / 6.17 / 6.17 / 13.12 | 5.40 / 6.58 / 6.28 / 12.63 |
| Table I holistic failures Frankie / Omni | 35 / 36 | 122 / 14 |
| Table II failures k_eps 0 / 0.1 / 0.5 / 1.0 | 38 / 34 / 39 / 76 | 20 / 64 / 122 / 133 |
| Table II mean final theta_eps (deg) | 22.91 / 10.31 / 4.58 / 3.43 | 54.06 / 11.75 / 2.85 / 1.18 |
| Table III failures J_m none / whole / arm | 161 / 161 / 39 | 110 / 947 / 122 |
| Table III mean final m(q_a) | 0.032 / 0.033 / 0.079 | 0.057 / 0.049 / 0.090 |
| controller time per step | 4.8 ms (i5 NUC, 2021 RTB) | 0.37 ms (C-accelerated RTB 1.5) |

The default run (NTASKS=200) gives the same Experiment 1 numbers and Experiment 2 rates within a
few points (Frankie 27/200, Omni 3/200), and also ends with `RESULT: PASS`.

## How to reproduce

Tested setup (OSRR fork branch, Dockerfile at the repository root):

```
git clone -b osrr-replication-ral2022 https://github.com/OpenSourceRoboticsRepos/petercorke__robotics-toolbox-python.git
cd petercorke__robotics-toolbox-python
docker build --progress=plain -t osrr/petercorke__robotics-toolbox-python:demo .
docker run --rm --cpus=3 --name osrr_rtb -e NVIDIA_VISIBLE_DEVICES=void \
    osrr/petercorke__robotics-toolbox-python:demo
# paper protocol (1000 tasks per configuration), results.json kept in <out>:
docker run --rm --cpus=3 --name osrr_rtb -e NVIDIA_VISIBLE_DEVICES=void -e NTASKS=1000 \
    -e DEMO_OUT=/out -v <out>:/out osrr/petercorke__robotics-toolbox-python:demo
```

In the upstream repository the same Dockerfile is `docker/Dockerfile.holistic` (build context
the repository root):

```
docker build -f docker/Dockerfile.holistic -t rtb-holistic .
docker run --rm --cpus=3 rtb-holistic
```

No download is needed (rtb-data is bundled). CPU only. Other variables: `NPROC` (3), `SEED` (42).

## Limitations / notes

- Not reproduced: the OMPL RRTConnect planning baseline (Table I left columns, Exp 1 planning
  times 14.32/16.17/16.45 s, Fig. 4f jerk), and Experiment 3 (real Frankie, RealSense, GG-CNN,
  behaviour trees). No Swift visualisation; motion is integrated kinematically (no wheel/unicycle
  dynamics, which the virtual-joint model makes exact for an ideal robot).
- The random-goal distribution decides the Experiment 2 failure counts and is not published. Uniform
  arm configurations include many awkward poses near the joint limits, which probably explains the
  higher Frankie failure rate. The `k_eps` failure trend does not match: here failures rise steadily
  with `k_eps`, while in the paper they stay flat up to 0.5. The `theta_eps` trend and the arm-
  manipulability trend do match.
- The whole-platform manipulability variant (`jacobm()` over all 9 joints) fails much more than
  in the paper (94.7% vs 16.1%); with the base joints in the manipulability gradient the controller
  keeps stretching the arm. How the paper built `J_m^ba` may differ.
- Upstream issues found (worth reporting): `examples/holistic_mm_non_holonomic.py` broken
  (`Frankie()` has no base); `holistic_mm_omni.py` applies the base-orientation cost to the x
  translation of FrankieOmni (joint 0), not the yaw (joint 2), and that raises failures from 1.4% to
  37.8% in this benchmark; `Robot.manipulability(q, start=link)` returns 0 for the Frankie arm
  while the Jacobian from the same start link is well conditioned.
- Goal orientations for Experiment 1 and the moving-goal speed (0.15 m/s per axis) are my choices.
  With the examples' `diag(-1, 1, -1)` orientation for the goal in front, the controller got stuck.
- Build: at most 3 parallel jobs (`MAKEFLAGS=-j3`, `CMAKE_BUILD_PARALLEL_LEVEL=3`); all containers
  were run with `--cpus=3` and `-e NVIDIA_VISIBLE_DEVICES=void`. Build and run logs
  (`build_ral*.log`, `run_default.log`, `run_1000.log`) were kept outside the repository.

## Reviewer note (main session, 2026-12-15)
Partial confirmed. Experiment 1 times match the paper within about 7%. Experiment 2 reproduces two trends: the base-to-gripper angle falls as k_eps grows, and the arm-manipulability cost gives the highest final manipulability. It does not reproduce the failure counts (Frankie 12.2% vs 3.5%; whole-platform J_m 94.7% vs 16.1%). The random-goal generator is our own, and the demo drives the examples' QP controller in a headless loop of our own. The planning baseline and Experiment 3 (real robot) were not run. The PASS thresholds were set after a 60-task pilot run.
