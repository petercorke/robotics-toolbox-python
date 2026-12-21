"""
Tests for CodeGenerator, which writes code for the dynamic terms of a DH robot

Each generated function is checked against the Toolbox's own numerical inertia,
coriolis, gravload and rne, in every language that can be compiled or run here.
"""

import ctypes
import importlib.util
import shutil
import subprocess

import numpy as np
import pytest

import roboticstoolbox as rtb

sympy = pytest.importorskip("sympy")

from roboticstoolbox.tools.codegen import CodeGenerator

RNG = np.random.default_rng(0)


def _states(n, k=3):
    """k random joint states (q, qd, qdd), of n joints"""
    return [tuple(RNG.uniform(-2, 2, size=(3, n))) for _ in range(k)]


def _expected(cg, q, qd, qdd):
    """the terms as the Toolbox computes them numerically"""
    robot = cg.robot  # without friction
    return {
        "inertia": robot.inertia(q),
        "coriolis": robot.coriolis(q, qd),
        "gravload": robot.gravload(q),
        "invdyn": robot.rne(q, qd, qdd),
    }


def _close(actual, expected):
    actual = np.asarray(actual, dtype=float).reshape(np.shape(expected))
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


# --------------------------------------------------------------------------- #
# the languages, each returns the four terms for a list of states


def _run_symbolic(cg, tmp_path, states):
    sp = sympy
    funcs = {
        "inertia": sp.lambdify([cg.q], cg.inertia(), "numpy", cse=True),
        "coriolis": sp.lambdify([cg.q, cg.qd], cg.coriolis(), "numpy", cse=True),
        "gravload": sp.lambdify([cg.q], cg.gravload(), "numpy", cse=True),
        "invdyn": sp.lambdify([cg.q, cg.qd, cg.qdd], cg.invdyn(), "numpy", cse=True),
    }
    return [
        {
            "inertia": funcs["inertia"](q),
            "coriolis": funcs["coriolis"](q, qd),
            "gravload": funcs["gravload"](q),
            "invdyn": funcs["invdyn"](q, qd, qdd),
        }
        for q, qd, qdd in states
    ]


def _run_python(cg, tmp_path, states):
    (file,) = cg.generate(tmp_path, lang="python")
    spec = importlib.util.spec_from_file_location(cg.name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return [
        {
            "inertia": module.inertia(q),
            "coriolis": module.coriolis(q, qd),
            "gravload": module.gravload(q),
            "invdyn": module.invdyn(q, qd, qdd),
        }
        for q, qd, qdd in states
    ]


def _run_c(cg, tmp_path, states):
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no C compiler")
    _, source = cg.generate(tmp_path, lang="c")
    lib = tmp_path / f"lib{cg.name}.so"
    subprocess.run(
        [cc, "-shared", "-fPIC", "-o", str(lib), str(source), "-lm"], check=True
    )
    dll = ctypes.CDLL(str(lib))
    n = cg.n
    vec = ctypes.c_double * n

    def call(term, *args, size):
        out = (ctypes.c_double * size)()
        getattr(dll, f"{cg.name}_{term}")(*[vec(*a) for a in args], out)
        return np.array(out)

    return [
        {
            "inertia": call("inertia", q, size=n * n),
            "coriolis": call("coriolis", q, qd, size=n * n),
            "gravload": call("gravload", q, size=n),
            "invdyn": call("invdyn", q, qd, qdd, size=n),
        }
        for q, qd, qdd in states
    ]


def _parse(stdout, n, states):
    """parse lines of numbers printed by a test program, in the order of the terms"""
    lines = iter(stdout.split("\n"))
    results = []
    for _ in states:
        result = {}
        for term in ("inertia", "coriolis", "gravload", "invdyn"):
            result[term] = np.array(next(lines).split(), dtype=float)
        results.append(result)
    return results


def _literal(values, lang):
    if lang == "cpp":
        return "{" + ", ".join(repr(float(v)) for v in values) + "}"
    return "[" + ", ".join(repr(float(v)) for v in values) + "]"


def _run_cpp(cg, tmp_path, states):
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    (header,) = cg.generate(tmp_path, lang="cpp")
    n = cg.n
    body = []
    for q, qd, qdd in states:
        body.append(
            f"{{ std::array<double, {n}> q{_literal(q, 'cpp')}, "
            f"qd{_literal(qd, 'cpp')}, qdd{_literal(qdd, 'cpp')};\n"
            f"  pm({cg.name}::inertia(q)); pm({cg.name}::coriolis(q, qd));\n"
            f"  pv({cg.name}::gravload(q)); pv({cg.name}::invdyn(q, qd, qdd)); }}"
        )
    main = (
        f'#include <cstdio>\n#include "{header.name}"\n'
        f"void pv(const std::array<double, {n}>& v) "
        '{ for (double x : v) std::printf("%.17g ", x); std::printf("\\n"); }\n'
        f"void pm(const std::array<std::array<double, {n}>, {n}>& m) "
        '{ for (auto& r : m) for (double x : r) std::printf("%.17g ", x); '
        'std::printf("\\n"); }\n'
        "int main() {\n" + "\n".join(body) + "\nreturn 0; }\n"
    )
    (tmp_path / "main.cpp").write_text(main)
    exe = tmp_path / "main_cpp"
    subprocess.run(
        [cxx, "-std=c++14", "-o", str(exe), str(tmp_path / "main.cpp")], check=True
    )
    out = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    return _parse(out.stdout, n, states)


def _run_rust(cg, tmp_path, states):
    rustc = shutil.which("rustc")
    if rustc is None:
        pytest.skip("no Rust compiler")
    (file,) = cg.generate(tmp_path, lang="rust")
    n = cg.n
    body = []
    for q, qd, qdd in states:
        body.append(
            f"{{ let q: [f64; {n}] = {_literal(q, 'rust')}; "
            f"let qd: [f64; {n}] = {_literal(qd, 'rust')}; "
            f"let qdd: [f64; {n}] = {_literal(qdd, 'rust')};\n"
            f"  pm(&robot::inertia(&q)); pm(&robot::coriolis(&q, &qd));\n"
            f"  pv(&robot::gravload(&q)); pv(&robot::invdyn(&q, &qd, &qdd)); }}"
        )
    main = (
        f'#[path = "{file.name}"]\nmod robot;\n'
        f'fn pv(v: &[f64; {n}]) {{ for x in v {{ print!("{{:?}} ", x); }} '
        "println!(); }\n"
        f"fn pm(m: &[[f64; {n}]; {n}]) {{ for r in m {{ for x in r "
        '{ print!("{:?} ", x); } } println!(); }\n'
        "fn main() {\n" + "\n".join(body) + "\n}\n"
    )
    (tmp_path / "main.rs").write_text(main)
    exe = tmp_path / "main_rs"
    subprocess.run(
        [rustc, "--edition", "2021", "-o", str(exe), str(tmp_path / "main.rs")],
        check=True,
        cwd=tmp_path,
    )
    out = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    return _parse(out.stdout, n, states)


RUNNERS = {
    "symbolic": _run_symbolic,
    "python": _run_python,
    "c": _run_c,
    "cpp": _run_cpp,
    "rust": _run_rust,
}


def _check(cg, tmp_path, lang):
    states = _states(cg.n)
    results = RUNNERS[lang](cg, tmp_path, states)
    for (q, qd, qdd), result in zip(states, results):
        expected = _expected(cg, q, qd, qdd)
        for term in expected:
            _close(result[term], expected[term])


# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def twolink():
    return CodeGenerator(rtb.models.DH.TwoLink())


@pytest.fixture(scope="module")
def puma3():
    # the first three links of the Puma 560: offsets, twists and real inertias,
    # but small enough to derive in a second or two
    puma = rtb.models.DH.Puma560()
    return CodeGenerator(
        rtb.DHRobot(puma.links[:3], name="puma3", gravity=puma.gravity)
    )


@pytest.fixture(scope="module")
def puma():
    return CodeGenerator(rtb.models.DH.Puma560())


@pytest.mark.parametrize("lang", list(RUNNERS))
def test_the_generated_terms_of_a_two_link_arm_match_the_toolbox(
    twolink, tmp_path, lang
):
    _check(twolink, tmp_path, lang)


@pytest.mark.parametrize("lang", list(RUNNERS))
def test_the_generated_terms_of_a_three_link_puma_match_the_toolbox(
    puma3, tmp_path, lang
):
    _check(puma3, tmp_path, lang)


@pytest.mark.slow
@pytest.mark.parametrize("lang", list(RUNNERS))
def test_the_generated_terms_of_the_puma560_match_the_toolbox(puma, tmp_path, lang):
    _check(puma, tmp_path, lang)


def test_the_inertia_matrix_is_symmetric(twolink):
    M = twolink.inertia()
    assert sympy.simplify(M - M.T) == sympy.zeros(*M.shape)


def test_coriolis_times_qd_is_the_velocity_torque(twolink):
    # C qd is the torque from RNE with zero gravity and acceleration
    q, qd, _ = _states(twolink.n, 1)[0]
    C = sympy.lambdify([twolink.q, twolink.qd], twolink.coriolis(), "numpy", cse=True)
    expected = twolink.robot.rne(q, qd, np.zeros(2), gravity=[0, 0, 0])
    _close(np.asarray(C(q, qd), dtype=float) @ qd, expected)


def test_friction_is_left_out():
    robot = rtb.models.DH.Puma560()
    assert any(abs(link.B) > 0 or np.any(link.Tc != 0) for link in robot.links)
    cg = CodeGenerator(robot)
    assert all(link.B == 0 and np.all(link.Tc == 0) for link in cg.robot.links)
    # and the robot passed in is unchanged
    assert any(abs(link.B) > 0 or np.any(link.Tc != 0) for link in robot.links)


def test_generate_writes_one_file_per_language_and_two_for_c(twolink, tmp_path):
    for lang, names in [
        ("c", ["robot_2_link.h", "robot_2_link.c"]),
        ("cpp", ["robot_2_link.hpp"]),
        ("rust", ["robot_2_link.rs"]),
        ("python", ["robot_2_link.py"]),
    ]:
        files = twolink.generate(tmp_path / lang, lang=lang)
        assert [f.name for f in files] == names
        assert all(f.read_text() for f in files)


def test_generate_writes_only_the_terms_asked_for(twolink, tmp_path):
    (file,) = twolink.generate(tmp_path, lang="python", terms=["gravload"])
    text = file.read_text()
    assert "def gravload(q):" in text
    assert "def inertia" not in text


def test_the_name_sets_the_file_names_and_c_prefix(tmp_path):
    cg = CodeGenerator(rtb.models.DH.TwoLink(), name="arm")
    header, _ = cg.generate(tmp_path, lang="c", terms=["gravload"])
    assert header.name == "arm.h"
    assert "void arm_gravload(const double q[2], double out[2]);" in header.read_text()


def test_code_returns_one_function(twolink):
    text = twolink.code("gravload", "rust")
    assert text.count("pub fn ") == 1
    assert "pub fn gravload(q: &[f64; 2]) -> [f64; 2]" in text


def test_the_rust_printer_keeps_the_parentheses_of_a_sum():
    from roboticstoolbox.tools.codegen import _rust_printer

    x, a, b = sympy.symbols("x a b", real=True)
    printer = _rust_printer()
    assert printer.doprint(-x * (a + b)) == "-x*(a + b)"
    assert printer.doprint(2 * x * (a + b)) == "2.0*x*(a + b)"


def test_unknown_term_or_language_is_an_error(twolink, tmp_path):
    with pytest.raises(ValueError, match="unknown term"):
        twolink.code("jacobian", "c")
    with pytest.raises(ValueError, match="unknown language"):
        twolink.code("inertia", "fortran")
    with pytest.raises(ValueError, match="unknown term"):
        twolink.generate(tmp_path, terms=["jacobian"])
    with pytest.raises(ValueError, match="unknown language"):
        twolink.generate(tmp_path, lang="fortran")


def test_a_robot_that_is_not_dh_is_an_error():
    with pytest.raises(TypeError, match="DHRobot"):
        CodeGenerator(rtb.models.ETS.Panda())


def test_a_robot_without_dynamics_is_an_error():
    with pytest.raises(ValueError, match="no dynamic parameters"):
        CodeGenerator(rtb.models.DH.Planar2())


def test_an_invalid_name_is_an_error():
    with pytest.raises(ValueError, match="not a valid identifier"):
        CodeGenerator(rtb.models.DH.TwoLink(), name="my arm")
