"""
Tests for CodeGenerator, which writes code for the dynamic terms of a DH robot

Each generated function is checked against the Toolbox's own numerical inertia,
coriolis, gravload and rne, in every language that can be compiled or run here.
"""

import ctypes
import gc
import importlib.util
import re
import shutil
import subprocess
import sys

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


def _run_compiled(cg, tmp_path, states):
    if not (shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")):
        pytest.skip("no C compiler")
    fast = cg.compile(tmp_path)
    return [
        {
            "inertia": fast.inertia(q),
            "coriolis": fast.coriolis(q, qd),
            "gravload": fast.gravload(q),
            "invdyn": fast.invdyn(q, qd, qdd),
        }
        for q, qd, qdd in states
    ]


RUNNERS = {
    "symbolic": _run_symbolic,
    "python": _run_python,
    "c": _run_c,
    "cpp": _run_cpp,
    "rust": _run_rust,
    "compiled": _run_compiled,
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


def test_the_inertia_matrix_is_exactly_symmetric(puma3):
    # exactly, with no simplification, so the generated code is symmetric to the bit
    M = puma3.inertia()
    assert M == M.T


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


def test_twists_and_offsets_that_are_multiples_of_pi_become_exact():
    from roboticstoolbox.tools.codegen import _exact_angle

    assert _exact_angle(np.pi / 2) == sympy.pi / 2
    assert _exact_angle(-np.pi) == -sympy.pi
    assert _exact_angle(0.0) == 0
    assert _exact_angle(0.3) is None

    puma = rtb.models.DH.Puma560()
    cg = CodeGenerator(rtb.DHRobot(puma.links[:3], gravity=puma.gravity))
    assert [link.alpha for link in cg.robot.links] == [sympy.pi / 2, 0, -sympy.pi / 2]
    # and the robot passed in keeps its numbers
    assert isinstance(puma.links[0].alpha, float)


def test_the_generated_code_has_no_tiny_constants(puma3):
    # #1090 review: cos(pi/2) as 6e-17 left terms like 1e-17 to 1e-50 in the code
    for term in ("inertia", "coriolis", "gravload", "invdyn"):
        exponents = re.findall(r"\de-(\d+)", puma3.code(term, "c"))
        assert all(int(e) < 12 for e in exponents), (term, exponents)


def test_prune_removes_coefficients_tiny_compared_with_the_largest():
    from roboticstoolbox.tools.codegen import _prune

    x, y = sympy.symbols("x y", real=True)
    expr = 2.5 * sympy.cos(x) + 3e-17 * y * sympy.sin(x) + 1e-40
    assert _prune(expr, 1e-12) == 2.5 * sympy.cos(x)
    assert _prune(expr, 0) == expr
    # a small coefficient that is not tiny compared with the largest stays
    assert _prune(2.5 * x + 1e-6 * y, 1e-12) == 2.5 * x + 1e-6 * y


def test_prune_none_keeps_every_term():
    cg = CodeGenerator(rtb.models.DH.TwoLink(), prune=None)
    assert cg.prune is None
    assert "def gravload(q):" in cg.code("gravload", "python")


def test_compile_checks_its_arguments(twolink, tmp_path):
    if not (shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")):
        pytest.skip("no C compiler")
    fast = twolink.compile(tmp_path, terms=["gravload"])
    assert fast.library.exists()
    assert not hasattr(fast, "inertia")
    with pytest.raises(ValueError, match="2 elements"):
        fast.gravload([0.1, 0.2, 0.3])
    with pytest.raises(TypeError, match="takes 1 arguments"):
        fast.gravload([0.1, 0.2], [0.3, 0.4])


def test_a_failed_compile_is_an_error(twolink, tmp_path):
    with pytest.raises(RuntimeError, match="compiling"):
        twolink.compile(tmp_path, cc="false")


def test_generate_does_not_overwrite_a_file_unless_asked(twolink, tmp_path):
    (file,) = twolink.generate(tmp_path, lang="python")
    file.write_text("# mine")
    with pytest.raises(FileExistsError, match="overwrite=True"):
        twolink.generate(tmp_path, lang="python")
    assert file.read_text() == "# mine"
    twolink.generate(tmp_path, lang="python", overwrite=True)
    assert "def gravload(q):" in file.read_text()


def test_generate_writes_nothing_if_any_c_file_exists(twolink, tmp_path):
    source = tmp_path / f"{twolink.name}.c"
    source.write_text("/* mine */")
    with pytest.raises(FileExistsError):
        twolink.generate(tmp_path, lang="c")
    assert not (tmp_path / f"{twolink.name}.h").exists()
    assert source.read_text() == "/* mine */"


def _need_cc():
    if not (shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")):
        pytest.skip("no C compiler")


@pytest.mark.skipif(
    sys.platform == "win32", reason="a loaded DLL cannot be deleted on Windows"
)
def test_compile_removes_its_temporary_folder(twolink):
    _need_cc()
    fast = twolink.compile(terms=["gravload"])
    folder = fast.library.parent
    assert folder.exists()
    del fast
    gc.collect()
    assert not folder.exists()


def test_compile_to_a_folder_checks_for_existing_files(twolink, tmp_path):
    _need_cc()
    twolink.compile(tmp_path, terms=["gravload"])
    with pytest.raises(FileExistsError):
        twolink.compile(tmp_path, terms=["gravload"])


def test_compiling_new_code_to_the_same_folder_loads_the_new_library(tmp_path):
    _need_cc()
    q = [0.3, -0.4]
    heavy = rtb.models.DH.TwoLink()
    for link in heavy.links:
        link.m = 3 * link.m
    light = CodeGenerator(rtb.models.DH.TwoLink(), name="arm")
    first = light.compile(tmp_path, terms=["gravload"])
    second = CodeGenerator(heavy, name="arm").compile(
        tmp_path, terms=["gravload"], overwrite=True
    )
    assert second.library != first.library
    _close(first.gravload(q), rtb.models.DH.TwoLink().gravload(q))
    _close(second.gravload(q), heavy.gravload(q))
    # the same code again reuses the library built for it
    again = light.compile(tmp_path, terms=["gravload"], overwrite=True)
    assert again.library == first.library
