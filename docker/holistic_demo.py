#!/usr/bin/env python
"""Headless replication of "A Holistic Approach to Reactive Mobile Manipulation"
(Haviland, Suenderhauf, Corke, RA-L 2022).

The controller is the one in examples/holistic_mm_non_holonomic.py and
examples/holistic_mm_omni.py (same QP, gains and velocity scaling), with the
Swift visualiser replaced by explicit Euler integration of the joint
velocities (dt = 0.025 s, as in the examples).

Experiment 1: Frankie reaches a goal 4 m in front / right / behind, and a moving
goal (paper: 5.42, 6.17, 6.17 and 13.12 s).
Experiment 2: random reachable goals within 4 m of {0}; failures for Frankie and
Omni-Frankie (Table I), k_eps sweep (Table II) and manipulability-cost variants
(Table III). NTASKS (default 200, paper 1000) sets the number of tasks.

Environment variables: NTASKS, NPROC (default 3), SEED (default 42),
DEMO_OUT (directory for results.json; default: a new temporary directory).
"""

import json
import math
import os
import sys
import tempfile
import time
from multiprocessing import Pool

import numpy as np
import qpsolvers as qp
import roboticstoolbox as rtb
from roboticstoolbox.models.URDF.URDFRobot import URDF_read
from spatialmath import SE3

DT = 0.025
MAX_TIME = 60.0  # simulated seconds before a random reaching task counts as failed


# --------------------------------------------------------------------------- robots
def make_frankie():
    """Non-holonomic Frankie (Omron base + Panda) from the bundled xacro.

    rtb.models.Frankie() at this commit is a plain Panda (the base was dropped,
    see examples/README.md), so the mobile model is rebuilt from
    rtbdata/xacro/qut_frankie_description/robots/frankie_arm_hand.urdf.xacro,
    the same file the 2022 model used.
    """
    links, _, _ = URDF_read(
        "qut_frankie_description/robots/frankie_arm_hand.urdf.xacro"
    )
    hand = [lk for lk in links if lk.name == "frankie_hand"][0]
    r = rtb.Robot(links, name="Frankie", manufacturer="QUT", gripper_links=hand)
    r.grippers[0].tool = SE3(0, 0, 0.1034)
    r.qdlim = np.array(
        [4.0, 4.0, 2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100, 3.0, 3.0]
    )
    r.qr = np.array([0, 0, 0, -0.3, 0, -2.2, 0, 2.0, np.pi / 4])
    return r


def robot_spec(kind):
    """Return (robot, number of virtual base joints, first arm link, base link)."""
    if kind == "frankie":
        r = make_frankie()
        nb = 2
    else:
        r = rtb.models.FrankieOmni()
        nb = 3
    joints = [lk for lk in r.links if lk.isjoint]
    arm_start = joints[nb].parent  # link carrying the first arm joint
    base_end = joints[nb - 1]  # link moved by the last virtual base joint
    return r, nb, arm_start, base_end


# ------------------------------------------------------------------- controller
def step_robot(r, nb, arm_start, Tep, k_eps=0.5, jm="arm", eps_idx=0):
    """One step of the holistic controller (examples/holistic_mm_*.py).

    eps_idx is the virtual base joint that gets the base-orientation cost
    -k_eps * theta_eps (eq. 13): the base rotation. That is joint 0 on Frankie;
    on FrankieOmni joint 0 is the x translation and the rotation is joint 2
    (examples/holistic_mm_omni.py uses c[0]; see the "omni-c0" configuration).
    """
    n = r.n
    wTe = r.fkine(r.q).A
    eTep = np.linalg.inv(wTe) @ Tep
    et = np.sum(np.abs(eTep[:3, -1]))

    Q = np.eye(n + 6)
    Q[:n, :n] *= 0.01  # k_a
    Q[:nb, :nb] *= 1.0 / et  # base joint cost 1/||e||
    Q[n:, n:] = (1.0 / et) * np.eye(6)  # slack cost

    v, _ = rtb.p_servo(wTe, Tep, 1.5)
    v[3:] *= 1.3

    Aeq = np.c_[r.jacobe(r.q), np.eye(6)]
    beq = v.reshape((6,))

    Ain = np.zeros((n + 6, n + 6))
    bin_ = np.zeros(n + 6)
    Ain[:n, :n], bin_[:n] = r.joint_velocity_damper(ps=0.1, pi=0.9, n=n)

    c = np.zeros(n + 6)
    if jm == "arm":
        c[nb:n] = -r.jacobm(start=arm_start).reshape((n - nb,))
    elif jm == "whole":
        c[:n] = -r.jacobm().reshape((n,))

    bTe = r.fkine(r.q, include_base=False).A
    theta_eps = math.atan2(bTe[1, -1], bTe[0, -1])
    c[eps_idx] = -k_eps * theta_eps

    lb = -np.r_[r.qdlim[:n], 10 * np.ones(6)]
    ub = np.r_[r.qdlim[:n], 10 * np.ones(6)]
    qd = qp.solve_qp(Q, c, Ain, bin_, Aeq, beq, lb=lb, ub=ub, solver="quadprog")
    if qd is None:
        return None, et, theta_eps
    qd = qd[:n]
    if et > 0.5:
        qd *= 0.7 / et
    else:
        qd *= 1.4
    return qd, et, theta_eps


def integrate(r, nb, base_end, qd):
    """Euler step, then fold the virtual base joints into the base transform."""
    r.q = r.q + qd * DT
    r._T = r.fkine(r.q, end=base_end).A
    q = r.q.copy()
    q[:nb] = 0
    r.q = q


def run_task(
    r,
    nb,
    arm_start,
    base_end,
    goal_fn,
    k_eps=0.5,
    jm="arm",
    eps_idx=0,
    max_time=MAX_TIME,
):
    """Drive to goal_fn(t) until et < 0.02 m. Returns dict with the outcome."""
    t = 0.0
    step_times = []
    while t < max_time:
        Tep = goal_fn(t)
        t0 = time.perf_counter()
        qd, et, theta_eps = step_robot(r, nb, arm_start, Tep, k_eps, jm, eps_idx)
        step_times.append(time.perf_counter() - t0)
        if qd is None:
            return dict(ok=False, t=t, why="qp", step_ms=1e3 * np.mean(step_times))
        if et < 0.02:
            # Yoshikawa manipulability of the arm (r.manipulability(start=...)
            # returns 0 at this commit, so it is computed from the arm Jacobian)
            Ja = r.jacob0(r.q, start=arm_start)
            m_arm = math.sqrt(max(np.linalg.det(Ja @ Ja.T), 0.0))
            return dict(
                ok=True,
                t=t,
                theta_eps=abs(math.degrees(theta_eps)),
                m_arm=float(m_arm),
                step_ms=1e3 * np.mean(step_times),
            )
        integrate(r, nb, base_end, qd)
        t += DT
    return dict(ok=False, t=t, why="timeout", step_ms=1e3 * np.mean(step_times))


def reset(r, nb):
    r._T = np.eye(4)
    r.q = r.qr.copy()


# ------------------------------------------------------------------ experiment 1
def experiment1():
    r, nb, arm_start, base_end = robot_spec("frankie")
    reset(r, nb)
    T0 = r.fkine(r.q).A
    # gripper pointing down, its x axis along the direction of travel; for the
    # goal behind this is diag(-1, 1, -1), the goal of examples/holistic_mm_*.py
    down = np.diag([1.0, -1.0, -1.0])

    def static(dx, dy):
        T = np.eye(4)
        T[:3, :3] = SE3.Rz(math.atan2(dy, dx)).R @ down
        T[:3, 3] = T0[:3, 3] + [dx, dy, -0.25]
        return lambda t: T

    def moving(t):
        # 4 m in front; moves forwards-left for 6 s, then right for 6 s, then stops
        # (speeds are not given in the paper: 0.15 m/s per axis chosen here)
        T = np.eye(4)
        T[:3, :3] = down
        s1 = min(t, 6.0)
        s2 = min(max(t - 6.0, 0.0), 6.0)
        T[:3, 3] = T0[:3, 3] + [4.0 + 0.15 * s1, 0.15 * s1 - 0.15 * s2, -0.25]
        return T

    cases = [
        ("1a front", static(4.0, 0.0), 5.42),
        ("1b right", static(0.0, -4.0), 6.17),
        ("1c behind", static(-4.0, 0.0), 6.17),
        ("1d moving", moving, 13.12),
    ]
    out = []
    for name, fn, paper in cases:
        reset(r, nb)
        res = run_task(r, nb, arm_start, base_end, fn)
        res.update(name=name, paper_s=paper)
        out.append(res)
        status = "reached" if res["ok"] else "FAILED (" + res["why"] + ")"
        extra = ""
        if res["ok"]:
            extra = ", final theta_eps %.1f deg, m(q_a) %.3f" % (
                res["theta_eps"],
                res["m_arm"],
            )
        print(
            "[demo] Exp %-10s %s in %.2f s (paper %.2f s)%s, %.2f ms/step"
            % (name, status, res["t"], paper, extra, res["step_ms"]),
            flush=True,
        )
    return out


# ------------------------------------------------------------------ experiment 2
def random_goals(kind, ntasks, seed):
    """Valid, reachable goals: FK of a random base pose (EE within 4 m of {0})
    and a random arm configuration inside the joint limits (margin 0.1 rad),
    end-effector between 0.1 and 1.5 m above the floor."""
    r, nb, _, _ = robot_spec(kind)
    rng = np.random.default_rng(seed)
    qlim = r.qlim[:, nb:]
    goals = []
    while len(goals) < ntasks:
        qa = rng.uniform(qlim[0] + 0.1, qlim[1] - 0.1)
        rad, ang, yaw = (
            4.0 * math.sqrt(rng.uniform()),
            rng.uniform(-np.pi, np.pi),
            rng.uniform(-np.pi, np.pi),
        )
        Tb = (SE3(rad * math.cos(ang), rad * math.sin(ang), 0) * SE3.Rz(yaw)).A
        r._T = Tb
        q = np.r_[np.zeros(nb), qa]
        T = r.fkine(q).A
        if np.linalg.norm(T[:2, 3]) <= 4.0 and 0.1 <= T[2, 3] <= 1.5:
            goals.append(T)
    return goals


_W = {}


def _worker(args):
    kind, k_eps, jm, eps_idx, Tep = args
    if kind not in _W:
        _W[kind] = robot_spec(kind)
    r, nb, arm_start, base_end = _W[kind]
    reset(r, nb)
    return run_task(r, nb, arm_start, base_end, lambda t: Tep, k_eps, jm, eps_idx)


def experiment2(ntasks, nproc, seed):
    configs = [
        ("frankie", 0.5, "arm", 0, "Frankie holistic k_eps=0.5, J_m=arm"),
        ("omni", 0.5, "arm", 2, "Omni-Frankie holistic k_eps=0.5, J_m=arm"),
        ("omni", 0.5, "arm", 0, "Omni-Frankie, example's c[0] (x not yaw)"),
        ("frankie", 0.0, "arm", 0, "Frankie k_eps=0.0"),
        ("frankie", 0.1, "arm", 0, "Frankie k_eps=0.1"),
        ("frankie", 1.0, "arm", 0, "Frankie k_eps=1.0"),
        ("frankie", 0.5, "none", 0, "Frankie J_m=(0b,0a)"),
        ("frankie", 0.5, "whole", 0, "Frankie J_m=J_m^ba(q) (whole platform)"),
    ]
    goals = {k: random_goals(k, ntasks, seed) for k in ("frankie", "omni")}
    out = []
    with Pool(nproc) as pool:
        for kind, k_eps, jm, eps_idx, label in configs:
            t0 = time.time()
            res = pool.map(
                _worker, [(kind, k_eps, jm, eps_idx, T) for T in goals[kind]]
            )
            ok = [x for x in res if x["ok"]]
            row = dict(
                label=label,
                kind=kind,
                k_eps=k_eps,
                jm=jm,
                eps_joint=eps_idx,
                ntasks=ntasks,
                failures=ntasks - len(ok),
                qp_failures=sum(1 for x in res if not x["ok"] and x["why"] == "qp"),
                mean_theta_eps=float(np.mean([x["theta_eps"] for x in ok]))
                if ok
                else None,
                mean_m_arm=float(np.mean([x["m_arm"] for x in ok])) if ok else None,
                mean_time=float(np.mean([x["t"] for x in ok])) if ok else None,
                step_ms=float(np.mean([x["step_ms"] for x in res])),
            )
            out.append(row)
            print(
                "[demo] Exp 2 %-42s failures %4d/%d (%.1f%%, %d QP infeasible); "
                "mean final theta_eps %.2f deg, m(q_a) %.3f, time %.2f s; "
                "%.2f ms/step; wall %.0f s"
                % (
                    label,
                    row["failures"],
                    ntasks,
                    100.0 * row["failures"] / ntasks,
                    row["qp_failures"],
                    row["mean_theta_eps"] or float("nan"),
                    row["mean_m_arm"] or float("nan"),
                    row["mean_time"] or float("nan"),
                    row["step_ms"],
                    time.time() - t0,
                ),
                flush=True,
            )
    return out


def main():
    ntasks = int(os.environ.get("NTASKS", "200"))
    nproc = int(os.environ.get("NPROC", "3"))
    seed = int(os.environ.get("SEED", "42"))
    outdir = os.environ.get("DEMO_OUT") or tempfile.mkdtemp(prefix="holistic_")
    os.makedirs(outdir, exist_ok=True)

    print(
        "[demo] Experiment 1 (Frankie, non-holonomic, holistic controller)", flush=True
    )
    e1 = experiment1()
    print(
        "[demo] Experiment 2 (%d random reaching tasks per configuration; paper "
        "1000: Table I failures Frankie 35, Omni 36; Table II k_eps 0/0.1/0.5/1.0 "
        "-> 38/34/39/76 failures, theta_eps 22.91/10.31/4.58/3.43 deg; Table III "
        "J_m none/whole/arm -> 161/161/39 failures, m(q_a) 0.032/0.033/0.079)" % ntasks,
        flush=True,
    )
    e2 = experiment2(ntasks, nproc, seed)

    path = os.path.join(outdir, "results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(experiment1=e1, experiment2=e2), f, indent=1)
    print("[demo] results written to " + path)

    by = {row["label"]: row for row in e2}
    by["Frankie k_eps=0.5"] = e2[0]
    theta = [
        by["Frankie k_eps=%s" % k]["mean_theta_eps"]
        for k in ("0.0", "0.1", "0.5", "1.0")
    ]
    m_none = by["Frankie J_m=(0b,0a)"]["mean_m_arm"]
    m_whole = by["Frankie J_m=J_m^ba(q) (whole platform)"]["mean_m_arm"]
    checks = [
        ("Exp 1a-1d all goals reached", all(x["ok"] for x in e1)),
        (
            "Exp 1a-1c times within 25% of the paper's",
            all(
                x["ok"] and abs(x["t"] - x["paper_s"]) <= 0.25 * x["paper_s"]
                for x in e1[:3]
            ),
        ),
        (
            "Exp 2 mean final theta_eps decreases with k_eps (Table II trend)",
            all(
                a is not None and b is not None and a > b
                for a, b in zip(theta, theta[1:])
            ),
        ),
        (
            "Exp 2 arm manipulability cost gives the highest final m(q_a) (Table III trend)",
            e2[0]["mean_m_arm"] > max(m_none or 0.0, m_whole or 0.0),
        ),
    ]
    for row in e2[:2]:
        checks.append(
            (
                "Exp 2 %s success rate >= 85%%" % row["label"],
                row["failures"] <= 0.15 * row["ntasks"],
            )
        )
    for name, ok in checks:
        print("[demo] CHECK %s: %s" % ("PASS" if ok else "FAIL", name))
    passed = all(ok for _, ok in checks)
    print("[demo] RESULT: " + ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
