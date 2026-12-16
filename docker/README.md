# Paper replication images

The files in this folder are independent replications of papers that use the
Robotics Toolbox for Python, made by the
[OpenSourceRoboticsRepos](https://github.com/OpenSourceRoboticsRepos) initiative.
Each image builds the toolbox from the source in this repository (including the
nanobind C++ extensions) and runs the paper's examples headless, on CPU only.

They are not part of CI or of the releases, and nothing else in the repository
depends on them.

| Dockerfile | Paper | What it runs |
|---|---|---|
| `Dockerfile.icra2021` | Corke and Haviland, "Not your grandmother's toolbox -- the Robotics Toolbox reinvented for Python", ICRA 2021 | `examples/icra2021.py` (without the Swift visualiser), fkine/Jacobian/IK timing and a pytest subset |
| `Dockerfile.holistic` (added in #1031) | Haviland, Suenderhauf and Corke, "A Holistic Approach to Reactive Mobile Manipulation", RA-L 2022 | Experiments 1 and 2 of `examples/holistic_mm_*.py`, without Swift |

## How to build and run

Build from the repository root, because the build context is the whole
repository. Each run prints `[demo] RESULT: PASS` or `[demo] RESULT: FAIL` at the end.

```
# ICRA 2021
docker build -f docker/Dockerfile.icra2021 -t rtb-icra2021 .
docker run --rm rtb-icra2021
# full unit-test suite instead of the demo
docker run --rm rtb-icra2021 pytest -q tests --ignore=tests/test_blocks.py -p no:cacheprovider

# RA-L 2022 holistic controller (NTASKS=200 random reaching tasks by default)
docker build -f docker/Dockerfile.holistic -t rtb-holistic .
docker run --rm rtb-holistic
# the paper's protocol, 1000 tasks per configuration (about 15 min)
docker run --rm -e NTASKS=1000 rtb-holistic
```

No GPU is needed. On a host whose default Docker runtime is nvidia, add
`-e NVIDIA_VISIBLE_DEVICES=void` to `docker run`.

Each replication has a log with the steps, results and notes:
`REPLICATION_LOG.md` (ICRA 2021) and `REPLICATION_LOG_RAL2022.md` (RA-L 2022).
