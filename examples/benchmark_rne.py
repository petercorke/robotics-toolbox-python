#!/usr/bin/env python
"""Benchmark the RNE implementations -- C extension (rne), pure Python
(rne_python), the generic ETS/Featherstone implementation (Robot.rne), and the C
code written by CodeGenerator and compiled with -O2 -- for both a single pose and a
1000-row trajectory.

The generated code is the closed-form torque expression for this robot, with its
inertial parameters and gravity baked in as constants.  It takes one pose per call,
so the trajectory time includes a Python loop over the rows.  The time to derive and
compile it (printed below) is paid once and is not in the table.

Uses rtb.models.DH.Panda() (7-DOF, mdh=True, real dynamics) rather than
Puma560: Robot.rne()'s Featherstone recursion structurally requires
joint-last ETS segments, true for MDH DHRobots, false for standard DH (see
rne.md issue 6) -- it simply doesn't apply to Puma560 at all (asserts
instead of silently miscomputing). Panda's DH variant is mdh=True, so all
three implementations genuinely apply here and can be compared fairly, on
the same robot, apples-to-apples.

The trajectory is N *distinct*, randomly-generated poses, not a tiled/
repeated single pose -- a uniform trajectory can't distinguish "this
implementation correctly processes N different rows" from "it silently
computes the same row N times" (relevant here since the C path now loops
the whole trajectory inside a single C++ call rather than once per row --
see rne.md plan step 7 and tests/test_fknm_fallback.py's
TestRneTrajectoryVaryingRows for the correctness side of this).

Riffs off benchmark_ik.py's ANSITable reporting and rne_compare.py's timing
harness.
"""

import time
import timeit

import numpy as np
from ansitable import ANSITable, Column

import roboticstoolbox as rtb
from roboticstoolbox.robot.Robot import Robot as RobotBase

from _cpu_info import cpu_info

robot = rtb.models.DH.Panda()
n = robot.n
rng = np.random.default_rng(0)

print(f"CPU: {cpu_info()}")
print(f"Robot: {robot.name}  (n={n}, mdh={bool(robot.mdh)})")
print()

# ---------------------------------------------------------------------------
# Correctness check first -- a timing comparison between implementations
# that don't actually agree with each other would be misleading.
#
# NB: this is only a *pairwise* (relative) check -- necessary but not
# sufficient, since all three could share a bug and still agree with each
# other. It's a sanity guard for this benchmark (catches a stale build or
# wrong branch before trusting the timing numbers below), not a proof of
# correctness. That proof lives in tests/test_fknm_fallback.py's
# TestTwoLinkAbsoluteGroundTruth (Spong et al.'s closed-form solution) and
# examples/rne_dh_convention_check.py's Lagrangian-identity check -- both
# independent of all three RNE implementations here.
# ---------------------------------------------------------------------------

q1 = rng.uniform(-np.pi, np.pi, n)
qd1 = rng.uniform(-2.0, 2.0, n)
qdd1 = rng.uniform(-2.0, 2.0, n)

tau_c = robot.rne(q1, qd1, qdd1)
tau_py = robot.rne_python(q1, qd1, qdd1)
tau_base = RobotBase.rne(robot, q1, qd1, qdd1)

# the generated code is derived symbolically, which takes a while, then built with
# the C compiler at -O2
print("Deriving and compiling the generated code (once) ...")
t0 = time.perf_counter()
generated = rtb.CodeGenerator(robot)
generated.invdyn()
t_derive = time.perf_counter() - t0
t0 = time.perf_counter()
compiled = generated.compile(terms=["invdyn"], flags=("-O2",))
t_compile = time.perf_counter() - t0
print(f"  derive {t_derive:.1f} s, generate and compile (-O2) {t_compile:.1f} s")
print()

# CodeGenerator leaves out friction, so compare with a robot that has none (Panda has
# no friction parameters, so this changes nothing for it)
frictionless = robot.nofriction(coulomb=True, viscous=True)
tau_gen = compiled.invdyn(q1, qd1, qdd1)

print("Correctness (single random pose):")
print(f"  max|C - rne_python|         = {np.max(np.abs(tau_c - tau_py)):.3e}")
print(f"  max|C - Robot.rne|          = {np.max(np.abs(tau_c - tau_base)):.3e}")
print(f"  max|rne_python - Robot.rne| = {np.max(np.abs(tau_py - tau_base)):.3e}")
tau_ref = frictionless.rne_python(q1, qd1, qdd1)
print(f"  max|generated - rne_python| = {np.max(np.abs(tau_gen - tau_ref)):.3e}")
print()

# ---------------------------------------------------------------------------
# Timing: single pose (1-off) and a 1000-row trajectory
# ---------------------------------------------------------------------------

N = 1000
Q = rng.uniform(-np.pi, np.pi, (N, n))
QD = rng.uniform(-2.0, 2.0, (N, n))
QDD = rng.uniform(-2.0, 2.0, (N, n))


def bench(fn, repeat=7):
    return min(timeit.repeat(fn, number=1, repeat=repeat))


def generated_traj(q, qd, qdd):
    """The generated code takes one pose, so a trajectory is a Python loop"""
    if q.ndim == 1:
        return compiled.invdyn(q, qd, qdd)
    return np.array([compiled.invdyn(a, b, c) for a, b, c in zip(q, qd, qdd)])


implementations = [
    ("C extension (rne)", lambda q, qd, qdd: robot.rne(q, qd, qdd)),
    ("pure Python (rne_python)", lambda q, qd, qdd: robot.rne_python(q, qd, qdd)),
    ("generic Robot.rne", lambda q, qd, qdd: RobotBase.rne(robot, q, qd, qdd)),
    ("generated C, -O2 (compile)", generated_traj),
]

results = []
for name, fn in implementations:
    t_single = bench(lambda fn=fn: fn(q1, qd1, qdd1))
    t_traj = bench(lambda fn=fn: fn(Q, QD, QDD))
    results.append((name, t_single, t_traj))

t_c_traj = results[0][2]
t_py_traj = results[1][2]

table = ANSITable(
    Column("Method", colalign="<", headalign="^"),
    Column("1 pose (us)", fmt="{:.2f}", headalign="^"),
    Column(f"{N}-row traj (ms)", fmt="{:.3f}", headalign="^"),
    Column("us/row", fmt="{:.2f}", headalign="^"),
    Column("speedup vs C (traj)", fmt="{:.1f}x", headalign="^"),
    Column("speedup vs Python (traj)", fmt="{:.1f}x", headalign="^"),
    border="thin",
)

for name, t_single, t_traj in results:
    table.row(
        name,
        t_single * 1e6,
        t_traj * 1e3,
        t_traj / N * 1e6,
        t_traj / t_c_traj,
        t_py_traj / t_traj,
    )

print(f"Timing over a {N}-row trajectory (distinct random poses, not tiled):")
table.print()
