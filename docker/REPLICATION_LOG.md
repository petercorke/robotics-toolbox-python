---
venue: ICRA
year: 2021
repo: petercorke__robotics-toolbox-python
url: https://github.com/petercorke/robotics-toolbox-python
commit: 9b316fa
paper: Not your grandmother’s toolbox – the Robotics Toolbox reinvented for Python
languages: Python, C/C++ (nanobind extensions), Jupyter Notebook
ros: none
upstream_docker: none
replication_files: Dockerfile (docker/Dockerfile.icra2021 in this branch), docker/run_demo.sh, docker/icra2021_demo.py
base_image: python:3.12-slim-bookworm
gpu_required: "no"
data: bundled (rtb-data package in the repo, robot meshes/URDFs)
demo: runs the paper's own example script examples/icra2021.py headless statement by statement (Swift browser part excluded), checks its numerical results (IK, analytic IK, Jacobian rank, Hessian, dynamics, collision), times C-accelerated kinematics/IK on the Panda, then runs a pytest subset of 379 tests
run_command: docker build --progress=plain -t osrr/petercorke__robotics-toolbox-python:demo . && docker run --rm --name osrr_rtb -e NVIDIA_VISIBLE_DEVICES=void osrr/petercorke__robotics-toolbox-python:demo
result: success
result_detail: "icra2021.py 83/84 statements run (only T.plot(label=...) fails, spatialmath API drift); 12/12 checks pass (ikine_a err 6e-16, rank(J(qr))=5, Hessian vs finite differences 5e-7, rne/accel 2e-15, collision near/far correct); Panda fkine 9.5 us, jacob0 6.2 us, C ik_LM 124 us/problem 1000/1000 solved; pytest subset 379 passed, 1 skipped; full suite 2878 passed, only failures from uninstalled optional extras (IPython, bdsim); RESULT: PASS"
fixes: none needed for the build (scikit-build-core + nanobind compile cleanly on Python 3.12); demo runs the paper script per statement so one stale call (T.plot label kwarg) does not abort it; Swift visualiser excluded (needs a browser); 3 slow tests (1-5 min each) deselected in the default demo; blocks tests need the optional bdsim extra
image_size: 1.67 GB
build_minutes: ~18 (slow apt/pip mirror; ~9 min apt, ~9 min pip incl. coal/eigenpy wheels)
work_minutes: ~75
date: "2026-12-11"
---

## Summary

The Robotics Toolbox for Python (RTB) is the library described in the ICRA 2021 paper by Corke and
Haviland. The repository HEAD (9b316fa, version 1.5.0) is far newer than the paper. It builds from
source in a plain `python:3.12-slim-bookworm` image (scikit-build-core compiles the `_fknm_c` and
`_frne_c` nanobind C++ extensions) with no fixes. The upstream file `examples/icra2021.py` holds the
paper's code examples. Run headless, 83 of its 84 top-level statements work. The one failure is
`T.plot(color="red", label="2")`: the current spatialmath `trplot` no longer accepts `label`. On top
of that script the demo runs 12 numerical checks, all of which pass. It also times the C-accelerated
kinematics and IK and runs 379 unit tests (all pass). Everything runs on the CPU; the GPU is not used.

## Repository

- `src/roboticstoolbox/`: `ets/` (ET/ETS with a C++ facade `fknm.py`), `robot/` (Robot, DHRobot,
  IK solvers, dynamics, C RNE), `models/` (DH, ETS, URDF models), `tools/` (trajectories, URDF),
  `mobile/` (planners, EKF/PF), `backends/` (PyPlot, Swift).
- `rtb-data/`: a separate data package with the meshes and URDFs (147 MB, installed from the repo).
- `examples/icra2021.py`: the paper's examples, Sections III-V.
- `tests/`: a large pytest suite.
- No Dockerfile upstream.

## Steps

1. Read the README, `pyproject.toml`, `CMakeLists.txt`, `examples/icra2021.py` and `AGENTS.md`. The
   build uses scikit-build-core + nanobind and needs Python >= 3.11.
2. Wrote the `Dockerfile` (python:3.12-slim-bookworm, build-essential and cmake). It runs
   `pip install ./rtb-data` and then `pip install ".[collision,qp,ik]" pytest pytest-timeout pyyaml`,
   and checks at build time that the compiled extensions import. The build passed on the first try:
   coal 3.0.3, numpy 2.5.5, matplotlib 3.11.2 and spatialmath were all installed from PyPI. Apt and
   pip were slow on this network, so the build took about 18 minutes.
3. First demo run: the script aborted at line 30 of `icra2021.py` with
   `TypeError("trplot() got an unexpected keyword argument 'label'")`. The fix was to run the script
   one top-level statement at a time (with `ast`). Each failure is recorded, and only
   `T.plot(...)` is accepted as a known API drift. The script stops before `backend = Swift()`, which
   opens a web browser.
4. Corrected my own checks against the current API:
   - `hessian0` returns shape (7,6,7), which matches the paper text.
   - `closest_point` returns `None` beyond `inf_dist=1.0`, so the check passes `inf_dist=10`.
   - The C `ik_*` solvers return an `IKSolution`.
   - `ikine_LM` uses random restarts, so the checks pass `seed=0` to make them deterministic.
5. Timed the pytest subset with `--durations`. Three tests account for 7 of the 7.5 minutes:
   `test_ik_lm_failure_returns_compact_q` (281 s), `test_IK_GN3` (92 s) and `test_catalog` (54 s).
   They are deselected in the default demo with `-k`. (A first attempt with `--deselect` and
   absolute paths did not match the node IDs.)
6. Ran the full suite separately (`pytest tests --ignore=tests/test_blocks.py`). Five modules fail to
   collect because they need the optional `bdsim>=1.5.0` extra (`roboticstoolbox.blocks`), which is
   not part of the paper. See Result for the outcome.

## Result

```
[demo]   icra2021.py line 30: 'T.plot(color="red", label="2")' -> TypeError("trplot() got an unexpected keyword argument 'label'")
[demo] icra2021.py: 83/84 top-level statements ran (17.6 s); failures: [30]
[demo] CHECK PASS: examples/icra2021.py (sections III-V, minus Swift) runs, no unexpected errors (1 failed, 0 unexpected)
[demo] CHECK PASS: Puma560 ikine_LM round trip (default tol) (iters=29, err=4.93e-05)
[demo] CHECK PASS: Puma560 analytic ikine_a config='lun' (err=6.03e-16)
[demo] CHECK PASS: Puma560 jacob0 at qr is singular (rank 5, paper Sec IV-D) (rank=5)
[demo] CHECK PASS: jtraj qz->qr 100 steps
[demo] CHECK PASS: ikine_LM on 200-pose Cartesian trajectory returns (200,6) (paper: sol.q.shape) (q shape (200, 6); poses solved to <1e-3: 186/200, aggregate success=False; ...)
[demo] CHECK PASS: Panda hessian0 shape (7,6,7) as in the paper (7, 6, 7)
[demo] CHECK PASS: Panda hessian0 matches finite-difference Jacobian (max err 5.0e-07)
[demo] CHECK PASS: Puma560 accel(rne(q,qd,qdd)) == qdd (max err 2.4e-15)
[demo] CHECK PASS: Puma560 inertia matrix symmetric positive definite
[demo] CHECK PASS: Panda collision checking (box near=collides, far=free) (near=True, far=False, far distance=2.411 m)
[demo] timing (Panda, 7 DoF, C-accelerated ETS, Python call overhead included):
[demo]   fkine              9.51 us/call
[demo]   eval (ndarray)     5.76 us/call
[demo]   jacob0             6.21 us/call
[demo]   jacobe             6.23 us/call
[demo]   hessian0           7.32 us/call
[demo]   ik_LM (Chan)     124.2 us/problem, success 1000/1000
[demo]   ik_GN            228.2 us/problem, success 1000/1000
[demo]   ik_NR            370.3 us/problem, success 1000/1000
[demo] SUMMARY: 12/12 checks passed
379 passed, 1 skipped, 3 deselected, 1 warning, 37 subtests passed in 214.53s (0:03:34)
[demo] RESULT: PASS
```

The full demo run took about 4 minutes wall time, with other replications loading the CPU.

Full upstream suite, run separately in the same image (`pytest /rtb/tests --ignore=tests/test_blocks.py --continue-on-collection-errors`, 11.5 min):

```
5 failed, 2878 passed, 27 skipped, 40 warnings, 5 errors, 266 subtests passed in 688.73s
```

All failures and errors come from optional extras that are not installed in the image:
- 4 `test_bin.py::TestRtbtool` tests: `rtbtool requires IPython and pygments` (the `tool` extra).
- `test_quintic_conditioning::test_bdsim_quintic_block_long_duration` and 5 collection errors:
  `roboticstoolbox.blocks needs bdsim 1.5.0` (the `blocks` extra).

No core test fails.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/petercorke__robotics-toolbox-python.git
cd petercorke__robotics-toolbox-python
docker build --progress=plain -t osrr/petercorke__robotics-toolbox-python:demo .
docker run --rm --name osrr_rtb osrr/petercorke__robotics-toolbox-python:demo
# full test suite (blocks tests need the optional bdsim extra):
docker run --rm osrr/petercorke__robotics-toolbox-python:demo \
    pytest -q -p no:cacheprovider /rtb/tests --ignore=/rtb/tests/test_blocks.py --continue-on-collection-errors
```

In this branch the Dockerfile is `docker/Dockerfile.icra2021`; from the repository root, build it with
`docker build -f docker/Dockerfile.icra2021 -t rtb-icra2021 .` (see `docker/README.md`).

On a host whose default Docker runtime is nvidia, add `-e NVIDIA_VISIBLE_DEVICES=void`. No GPU is
needed.

## Limitations / notes

- **Repository version.** HEAD is RTB 1.5.0 (2026), not the 2021 release. The paper's API has
  mostly survived; the only break in `icra2021.py` is the `label=` keyword of `SE3.plot`/`trplot`.
- **Swift not exercised.** The Swift web visualiser (last block of `icra2021.py`, Sec. V-C) needs a
  browser. Matplotlib plots (`T.plot`, `puma.plot`, `xplot`, `panda.plot`) are rendered with Agg and
  saved to a temporary directory inside the container (or to `$RTB_DEMO_OUT` if set).
- **Cartesian trajectory IK.** `ikine_LM` on the paper's 200-pose `ctraj` returns the (200,6) array
  shown in the paper, but only 186/200 poses converge. With identity orientation the tool points
  straight up, which is hard for the Puma. The paper only shows the shape.
- **Timing.** From Python, the C-accelerated fkine/jacob0 calls take about 6-10 µs, call overhead
  included. The README's "<1 µs" figure refers to the C core alone and was not measured in
  isolation. Numerical IK with the C `ik_LM` takes 124 µs/problem with 100% success on 1000 random
  Panda poses, using `examples/benchmark_ik.py` settings.
- **Deselected tests.** Three slow tests are deselected in the default demo. The `blocks` tests are
  not run because they need the optional `bdsim` extra.
