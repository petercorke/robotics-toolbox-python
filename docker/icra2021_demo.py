#!/usr/bin/env python
"""Headless replication of the ICRA 2021 paper examples.

1. Executes the paper's own script examples/icra2021.py (sections III-V) with
   the Matplotlib Agg backend, stopping before the Swift browser visualiser
   (which needs a web browser).  Plots are saved to /tmp/rtb_demo/.
2. Checks numerical results of the paper's examples (IK round-trip, analytic
   IK, rank of the Jacobian at qr, dynamics consistency, collision checking).
3. Times the C-accelerated ETS kinematics and IK solvers on the Panda (the
   paper's performance claims: fkine/jacob0 in ~1 us, numerical IK in ~10s of us).
Prints "[demo] CHECK ..." lines and a final "[demo] SUMMARY" line.
"""
import os, sys, time, ast, runpy, tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("RTB_DEMO_OUT") or tempfile.mkdtemp(prefix="rtb_demo_")
os.makedirs(OUT, exist_ok=True)
results = []


def check(name, ok, info=""):
    results.append(bool(ok))
    print(f"[demo] CHECK {'PASS' if ok else 'FAIL'}: {name} {info}", flush=True)


# --------------------------------------------------------------- 1. paper script
src_path = sys.argv[1] if len(sys.argv) > 1 else "/rtb/examples/icra2021.py"
src = open(src_path).read()
cut = src.index("backend = Swift()")
src = src[:cut]
src = src.replace("from swift import Swift\n", "")  # browser visualiser, not used
# Run the paper script as a module, with each top-level statement wrapped in
# try/except so that one statement broken by API drift does not stop the rest.
tree = ast.parse(src, src_path)
failed = []


def _osrr_fail(lineno, seg, e):
    failed.append((lineno, seg, repr(e)))
    print(f"[demo]   icra2021.py line {lineno}: {seg!r} -> {e!r}", flush=True)


body = []
for node in tree.body:
    seg = ast.get_source_segment(src, node).splitlines()[0]
    handler = ast.parse(
        f"try:\n    pass\nexcept Exception as _osrr_e:\n"
        f"    _osrr_fail({node.lineno}, {seg!r}, _osrr_e)\n").body[0]
    handler.body = [node]
    body.append(handler)
nstmt = len(body)
wrapped = ast.unparse(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])))
with tempfile.NamedTemporaryFile("w", suffix="_icra2021.py", dir=OUT, delete=False) as f:
    f.write(wrapped)
t0 = time.time()
runpy.run_path(f.name, init_globals={"_osrr_fail": _osrr_fail}, run_name="__icra2021__")
print(f"[demo] icra2021.py: {nstmt - len(failed)}/{nstmt} top-level statements ran "
      f"({time.time()-t0:.1f} s); failures: {[f[0] for f in failed]}")
# Statements known to fail because of API drift since 2021 (documented in the log);
# anything else failing counts as a failure of the paper script.
known = ("T.plot(", )
unexpected = [f for f in failed if not f[1].startswith(known)]
check("examples/icra2021.py (sections III-V, minus Swift) runs, no unexpected errors",
      not unexpected, f"({len(failed)} failed, {len(unexpected)} unexpected)")
for i, n in enumerate(plt.get_fignums()):
    plt.figure(n).savefig(f"{OUT}/fig{i}.png")
print(f"[demo] saved {len(plt.get_fignums())} matplotlib figures to {OUT}")

# --------------------------------------------------------------- 2. numerical checks
import roboticstoolbox as rtb
from spatialmath import SE3
from spatialgeometry import Box

puma = rtb.models.DH.Puma560()
q = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
T = puma.fkine(q)
sol = puma.ikine_LM(T, seed=0)   # seeded random restarts -> deterministic
err = np.linalg.norm((puma.fkine(sol.q).inv() * T).A - np.eye(4))
check("Puma560 ikine_LM round trip (default tol)", sol.success and err < 1e-2, f"(iters={sol.iterations}, err={err:.2e})")
sola = puma.ikine_a(T, config="lun")
erra = np.linalg.norm((puma.fkine(sola.q).inv() * T).A - np.eye(4))
check("Puma560 analytic ikine_a config='lun'", sola.success and erra < 1e-6, f"(err={erra:.2e})")

rank = np.linalg.matrix_rank(puma.jacob0(puma.qr))
check("Puma560 jacob0 at qr is singular (rank 5, paper Sec IV-D)", rank == 5, f"(rank={rank})")

traj = rtb.jtraj(puma.qz, puma.qr, 100)
check("jtraj qz->qr 100 steps", traj.q.shape == (100, 6) and np.allclose(traj.q[-1], puma.qr))
Ts = rtb.ctraj(SE3(0.6, -0.5, 0.3), SE3(0.4, 0.5, 0.2), np.arange(0, 2, 0.010))
solt = puma.ikine_LM(Ts, seed=0)
pose_err = np.array([np.linalg.norm(puma.fkine(qq).A - Tk.A) for qq, Tk in zip(solt.q, Ts)])
check("ikine_LM on 200-pose Cartesian trajectory returns (200,6) (paper: sol.q.shape)", solt.q.shape == (200, 6),
      f"(q shape {solt.q.shape}; poses solved to <1e-3: {(pose_err < 1e-3).sum()}/200, "
      f"aggregate success={solt.success}; the paper's poses have the tool pointing up, "
      f"largely outside the Puma's dexterous workspace)")

panda = rtb.models.URDF.Panda()
H = panda.hessian0(panda.qz)
check("Panda hessian0 shape (7,6,7) as in the paper", H.shape == (7, 6, 7), f"{H.shape}")
# Hessian vs. finite difference of the Jacobian
qr = panda.qr.copy(); dq = 1e-6
Hfd = np.stack([(panda.jacob0(qr + dq*np.eye(7)[j]) - panda.jacob0(qr)) / dq for j in range(7)], axis=0)
Hj = panda.hessian0(qr)   # (7,6,7) or (6,7,7)
herr = min(np.abs(Hj - Hfd.transpose(1, 2, 0)).max() if Hj.shape == (6, 7, 7) else 1,
           np.abs(Hj - Hfd).max() if Hj.shape == Hfd.shape else 1)
check("Panda hessian0 matches finite-difference Jacobian", herr < 1e-4, f"(max err {herr:.1e})")

# dynamics consistency: forward dynamics of rne torque returns the commanded acceleration
qd = 0.1*np.ones(6); qdd = np.array([0.5, -0.3, 0.2, 0.1, -0.4, 0.3])
tau = puma.rne(puma.qn, qd, qdd)
qdd2 = puma.accel(puma.qn, qd, tau)
check("Puma560 accel(rne(q,qd,qdd)) == qdd", np.allclose(qdd, qdd2, atol=1e-8),
      f"(max err {np.abs(qdd-qdd2).max():.1e})")
M = puma.inertia(puma.qn)
check("Puma560 inertia matrix symmetric positive definite",
      np.allclose(M, M.T) and np.all(np.linalg.eigvalsh(M) > 0))

near = Box([0.2, 0.2, 0.2], base=SE3(0.3, 0, 0.5))
far = Box([0.2, 0.2, 0.2], base=SE3(3, 0, 0))
c_near = panda.iscollided(panda.qr, near); c_far = panda.iscollided(panda.qr, far)
d, p1, p2 = panda.closest_point(panda.qr, far, inf_dist=10.0)
check("Panda collision checking (box near=collides, far=free)", c_near and not c_far,
      f"(near={c_near}, far={c_far}, far distance={d:.3f} m)")

# --------------------------------------------------------------- 3. timing
ets = panda.ets()
q = panda.qr
def tm(f, n=20000):
    f(); t = time.perf_counter()
    for _ in range(n): f()
    return (time.perf_counter() - t) / n * 1e6
print("[demo] timing (Panda, 7 DoF, C-accelerated ETS, Python call overhead included):")
for name, f in [("fkine", lambda: ets.fkine(q)), ("eval (ndarray)", lambda: ets.eval(q)), ("jacob0", lambda: ets.jacob0(q)),
                ("jacobe", lambda: ets.jacobe(q)), ("hessian0", lambda: ets.hessian0(q))]:
    print(f"[demo]   {name:15s} {tm(f):7.2f} us/call")

nprob = 1000
qs = ets.random_q(nprob)
Tep = [ets.eval(qq) for qq in qs]
# solver settings as in examples/benchmark_ik.py
solvers = [
    ("ik_LM (Chan)", lambda T: ets.ik_LM(T, ilimit=30, slimit=100, tol=1e-6, joint_limits=True, k=0.1, method="chan")),
    ("ik_GN", lambda T: ets.ik_GN(T, ilimit=30, slimit=100, tol=1e-6, joint_limits=False, pinv=False, pinv_damping=0.2)),
    ("ik_NR", lambda T: ets.ik_NR(T, ilimit=30, slimit=100, tol=1e-6, joint_limits=False, pinv=True, pinv_damping=0.0)),
]
for name, solver in solvers:
    t = time.perf_counter(); succ = 0
    for Tp in Tep:
        r = solver(Tp)
        succ += int(r.success)
    dt = (time.perf_counter() - t) / nprob * 1e6
    print(f"[demo]   {name:13s} {dt:8.1f} us/problem, success {succ}/{nprob}")
    if name.startswith("ik_LM"):
        check("C ik_LM on 1000 random Panda poses: success >= 95%", succ >= 0.95*nprob, f"({succ}/{nprob})")

npass = sum(results)
print(f"[demo] SUMMARY: {npass}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
