r"""
Code generation for the closed-form dynamic terms of a manipulator

The equations of motion of a serial-link manipulator are

.. math::

    \mathbf{M}(\mathbf{q}) \ddot{\mathbf{q}}
    + \mathbf{C}(\mathbf{q}, \dot{\mathbf{q}}) \dot{\mathbf{q}}
    + \mathbf{g}(\mathbf{q}) = \boldsymbol{\tau}

where :math:`\mathbf{M}` is the joint-space inertia matrix, :math:`\mathbf{C}` is the
Coriolis and centripetal (velocity coupling) matrix and :math:`\mathbf{g}` is the
gravity load.  The Toolbox computes these numerically, by calling the recursive
Newton-Euler algorithm (RNE) many times.  Here the same algorithm is evaluated once
with symbolic joint coordinates, which gives each term as a closed-form expression,
and the expression is written out as source code in C, C++, Rust or Python.  The
generated code has no dependencies, needs no Toolbox at run time, and is much faster
than calling RNE, so it suits embedded controllers and simulators.

This follows the ``@CodeGenerator`` class of the MATLAB version of the Toolbox,
contributed by Joern Malzahn in 2012.

.. rubric:: Notes

- Each term is computed by the same method as the numerical one, so ``inertia()``
  matches :meth:`~roboticstoolbox.robot.Dynamics.DynamicsMixin.inertia`,
  ``coriolis()`` matches
  :meth:`~roboticstoolbox.robot.Dynamics.DynamicsMixin.coriolis` and ``gravload()``
  matches :meth:`~roboticstoolbox.robot.Dynamics.DynamicsMixin.gravload`, to within
  rounding.
- Joint friction is not included: Coulomb friction is not a smooth function of the
  joint velocity, and the viscous friction of a joint is its own term.
- The inertial parameters, and the gravity vector, are those of the robot when the
  generator is created.  They become constants in the generated code.
- A twist, joint offset or fixed joint angle that is a multiple of
  :math:`\\pi/12`, such as the :math:`\\pm\\pi/2` twists of most arms, is made exact
  before the terms are derived, so that :math:`\\cos(\\pi/2)` is 0 and not
  :math:`6 \\times 10^{-17}`.
- Any coefficient still smaller than ``prune`` times the largest coefficient of its
  expression is removed.
- The expressions are not simplified, which for a six-axis robot takes a very long
  time.  Common subexpressions are found and computed once instead, so the code is
  compact.
- Only robots described by Denavit-Hartenberg parameters,
  :class:`~roboticstoolbox.robot.DHRobot.DHRobot`, are supported.
- SymPy is required: ``pip install roboticstoolbox-python[ik]``.

.. rubric:: References

- Robotics, Vision & Control in Python, 3rd Ed., P. Corke, Springer, 2023,
  Chap. 9.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import shutil
import subprocess  # nosec B404
import sys
import tempfile
import weakref
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from roboticstoolbox.tools.types import ArrayLike, NDArray

if TYPE_CHECKING:  # pragma: no cover
    from roboticstoolbox.robot.DHRobot import DHRobot

#: the dynamic terms that can be generated, with the names of their arguments
_TERMS: dict[str, tuple[str, ...]] = {
    "inertia": ("q",),
    "coriolis": ("q", "qd"),
    "gravload": ("q",),
    "invdyn": ("q", "qd", "qdd"),
}

#: the languages that can be generated, with the file extensions
_LANGUAGES: dict[str, tuple[str, ...]] = {
    "c": (".h", ".c"),
    "cpp": (".hpp",),
    "rust": (".rs",),
    "python": (".py",),
}

_DESCRIPTIONS = {
    "inertia": "joint-space inertia matrix M(q)",
    "coriolis": "Coriolis and centripetal matrix C(q, qd)",
    "gravload": "gravity load g(q)",
    "invdyn": "inverse dynamics tau = M(q) qdd + C(q, qd) qd + g(q)",
}


def _import_sympy() -> Any:
    try:
        import sympy
    except ImportError as err:  # pragma: no cover
        raise ImportError(
            "code generation needs SymPy: pip install roboticstoolbox-python[ik]"
        ) from err
    return sympy


def _unit(n: int, *ones: int) -> NDArray:
    """
    A vector of n SymPy integers, 1 at the indices ``ones`` and 0 elsewhere

    Integers and not floats, so that RNE gives exact 0 and 1 coefficients when it
    teases the terms apart.
    """
    sp = _import_sympy()
    vector = np.array([sp.S.Zero] * n, dtype=object)
    for i in ones:
        vector[i] = sp.S.One
    return vector


def _exact_angle(value: Any) -> Any:
    """An angle that is a multiple of pi/12 as an exact SymPy number, else None"""
    sp = _import_sympy()
    if isinstance(value, sp.Basic) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return None
    angle = float(value)
    ratio = Fraction(angle / np.pi).limit_denominator(12)
    if abs(float(ratio) * np.pi - angle) > 1e-12:
        return None
    return sp.pi * sp.Rational(ratio.numerator, ratio.denominator)


def _exact_angles(robot: Any) -> None:
    """Replace the numerical angles of the links by exact values, in place"""
    for link in robot.links:
        names = ["alpha", "offset"] + (["theta"] if link.isprismatic else [])
        for name in names:
            exact = _exact_angle(getattr(link, name))
            if exact is not None:
                setattr(link, name, exact)


def _prune(expr: Any, threshold: float) -> Any:
    """
    Remove the terms whose coefficient is tiny compared with the largest

    A product, or a constant, whose numerical coefficient is smaller in magnitude than
    ``threshold`` times the largest coefficient anywhere in ``expr`` becomes zero.  A
    shared subexpression is visited once, so this is fast for the big unexpanded
    expressions of RNE.
    """
    sp = _import_sympy()
    biggest = 0.0
    seen: set[Any] = set()
    stack = [expr]
    while stack:
        e = stack.pop()
        if e in seen:
            continue
        seen.add(e)
        if e.is_Float or e.is_Mul:
            coefficient = e.as_coeff_Mul()[0]
            if coefficient.is_Number:
                biggest = max(biggest, abs(float(coefficient)))
        stack.extend(e.args)
    cut = threshold * biggest
    if cut == 0:
        return expr

    done: dict[Any, Any] = {}

    def walk(e: Any) -> Any:
        if e in done:
            return done[e]
        if e.is_Float:
            result = sp.S.Zero if abs(e) < cut else e
        elif e.is_Atom:
            result = e
        else:
            coefficient = e.as_coeff_Mul()[0] if e.is_Mul else None
            if (
                coefficient is not None
                and coefficient.is_Float
                and abs(coefficient) < cut
            ):
                result = sp.S.Zero
            else:
                result = e.func(*[walk(a) for a in e.args])
        done[e] = result
        return result

    return walk(expr)


class CompiledDynamics(SimpleNamespace):
    """
    The compiled dynamic terms returned by :meth:`CodeGenerator.compile`

    It has one function for each term compiled, and ``library``, the path of the
    shared library.
    """


class CodeGenerator:
    """
    Generate code for the dynamic terms of a manipulator

    :param robot: robot with dynamic parameters, described by DH parameters
    :param name: base name for the generated files, and the namespace or module of
        the generated functions, defaults to a name made from the robot's name
    :param prune: remove any coefficient smaller than this times the largest
        coefficient of its expression; 0 or None keeps every term
    :raises TypeError: if ``robot`` is not a ``DHRobot``
    :raises ValueError: if ``robot`` has no dynamic parameters

    The terms are computed symbolically when first asked for, which takes about 10
    seconds for a six-axis robot such as the Puma 560, and are then kept.

    .. rubric:: Examples

    .. runblock:: pycon

        >>> import roboticstoolbox as rtb
        >>> robot = rtb.models.DH.TwoLink()
        >>> cg = rtb.CodeGenerator(robot)
        >>> cg.gravload()
        >>> print(cg.code("gravload", "c"))

    To write all the terms to files, or to compile them and call them from Python.
    This is not run when the documentation is built, because deriving the terms of
    the Puma 560 takes about 10 seconds.

    .. code-block:: python

        puma = rtb.models.DH.Puma560()
        cg = rtb.CodeGenerator(puma)
        cg.generate("build", lang="rust")  # writes build/puma_560.rs
        fast = cg.compile()  # builds the C code and loads it
        fast.inertia(puma.qn)

    .. versionadded:: 1.7.0

    .. seealso:: :meth:`~roboticstoolbox.robot.DHRobot.DHRobot.rne_python`
    """

    def __init__(
        self, robot: DHRobot, name: str | None = None, prune: float | None = 1e-12
    ):
        from roboticstoolbox.robot.DHRobot import DHRobot

        if not isinstance(robot, DHRobot):
            raise TypeError("code generation is only supported for a DHRobot")
        robot._require_dynamics()

        sp = _import_sympy()

        # friction is not part of M, C or g
        self.robot = robot.nofriction(coulomb=True, viscous=True)
        self.robot_name = robot.name
        # exact twists and offsets, so cos(pi/2) is 0 and not 6e-17
        _exact_angles(self.robot)
        self.prune = prune
        self.n = robot.n
        if name is None:
            name = re.sub(r"\W+", "_", robot.name).strip("_").lower() or "robot"
            if not name.isidentifier():
                name = "robot_" + name
        if not name.isidentifier():
            raise ValueError(f"name {name!r} is not a valid identifier")
        self.name = name

        n = self.n
        self.q = sp.symbols(f"q0:{n}", real=True)
        self.qd = sp.symbols(f"qd0:{n}", real=True)
        self.qdd = sp.symbols(f"qdd0:{n}", real=True)
        self._terms: dict[str, Any] = {}
        self._cse: dict[str, Any] = {}

    def __repr__(self) -> str:
        return f"CodeGenerator({self.robot_name!r}, name={self.name!r})"

    def _rne(self, qd: Any, qdd: Any, gravity: Any = None) -> Any:
        """RNE with symbolic joint coordinates, result is a column vector"""
        sp = _import_sympy()
        tau = self.robot.rne_python(np.array(self.q), qd, qdd, gravity=gravity)
        return sp.Matrix(np.ravel(tau))

    def gravload(self) -> Any:
        """
        Symbolic gravity load

        :returns: gravity load :math:`\\mathbf{g}(\\mathbf{q})`
        :rtype: sympy.Matrix(n,1)

        Computed in the same way as
        :meth:`~roboticstoolbox.robot.Dynamics.DynamicsMixin.gravload`, by RNE with
        zero joint velocity and acceleration.
        """
        if "gravload" not in self._terms:
            z = _unit(self.n)
            self._terms["gravload"] = self._rne(z, z)
        return self._terms["gravload"]

    def inertia(self) -> Any:
        """
        Symbolic joint-space inertia matrix

        :returns: inertia matrix :math:`\\mathbf{M}(\\mathbf{q})`
        :rtype: sympy.Matrix(n,n)

        Computed in the same way as
        :meth:`~roboticstoolbox.robot.Dynamics.DynamicsMixin.inertia`: column j is the
        torque, from RNE with zero gravity and velocity, for a unit acceleration of
        joint j.  It includes the reflected motor inertia.

        Only the lower triangle is taken from the RNE results and it is copied to the
        upper triangle, so the matrix is exactly symmetric, and the generated code
        computes each distinct element once.
        """
        if "inertia" not in self._terms:
            sp = _import_sympy()
            n = self.n
            z = _unit(n)
            M = sp.zeros(n, n)
            for j in range(n):
                column = self._rne(z, _unit(n, j), gravity=_unit(3))
                for i in range(j, n):
                    M[i, j] = M[j, i] = column[i]
            self._terms["inertia"] = M
        return self._terms["inertia"]

    def coriolis(self) -> Any:
        """
        Symbolic Coriolis and centripetal matrix

        :returns: velocity coupling matrix :math:`\\mathbf{C}(\\mathbf{q}, \\dot{\\mathbf{q}})`
        :rtype: sympy.Matrix(n,n)

        Computed in the same way as
        :meth:`~roboticstoolbox.robot.Dynamics.DynamicsMixin.coriolis`, from the
        torques due to unit velocities of one joint (the centripetal terms) and of a
        pair of joints (the Coriolis terms), which takes :math:`n(n+1)/2` evaluations
        of RNE.
        """
        if "coriolis" not in self._terms:
            sp = _import_sympy()
            n = self.n
            z = _unit(n)
            g0 = _unit(3)
            qd = self.qd
            half = sp.Rational(1, 2)

            # torque due to a unit velocity of joint i alone: the qd_i^2 terms
            Csq = [self._rne(_unit(n, i), z, gravity=g0) for i in range(n)]

            # the terms of each element of C, summed once at the end because
            # adding to an element again and again is slow for big expressions
            terms: list[list[list[Any]]] = [[[] for _ in range(n)] for _ in range(n)]
            for i in range(n):
                for j in range(i + 1, n):
                    # torque due to unit velocity of joints i and j, less the
                    # squared terms, is the coefficient of qd_i qd_j
                    tau = self._rne(_unit(n, i, j), z, gravity=g0) - Csq[i] - Csq[j]
                    for k in range(n):
                        terms[k][j].append(half * tau[k] * qd[i])
                        terms[k][i].append(half * tau[k] * qd[j])
            for i in range(n):
                for k in range(n):
                    terms[k][i].append(Csq[i][k] * qd[i])
            C = sp.Matrix(n, n, lambda k, j: sp.Add(*terms[k][j]))
            self._terms["coriolis"] = C
        return self._terms["coriolis"]

    def invdyn(self) -> Any:
        """
        Symbolic inverse dynamics

        :returns: joint torque :math:`\\boldsymbol{\\tau}(\\mathbf{q}, \\dot{\\mathbf{q}}, \\ddot{\\mathbf{q}})`
        :rtype: sympy.Matrix(n,1)

        The torque :math:`\\mathbf{M} \\ddot{\\mathbf{q}} + \\mathbf{C} \\dot{\\mathbf{q}} + \\mathbf{g}`,
        computed by one evaluation of RNE with symbolic joint coordinates, velocities
        and accelerations, which is what
        :meth:`~roboticstoolbox.robot.DHRobot.DHRobot.rne` computes for the robot
        without friction.
        """
        if "invdyn" not in self._terms:
            self._terms["invdyn"] = self._rne(np.array(self.qd), np.array(self.qdd))
        return self._terms["invdyn"]

    # ------------------------------------------------------------------------ #

    def code(self, term: str, lang: str = "c") -> str:
        """
        Source code for one dynamic term

        :param term: the term: ``"inertia"``, ``"coriolis"``, ``"gravload"`` or
            ``"invdyn"``
        :param lang: the language: ``"c"``, ``"cpp"``, ``"rust"`` or ``"python"``
        :returns: the definition of a function that computes the term
        :raises ValueError: for an unknown term or language

        The function is named for the term, prefixed by :attr:`name` and an
        underscore in C.  Its arguments are arrays of length n, ``q``, ``qd`` and
        ``qdd`` as the term needs.  A matrix is returned in row-major order:

        ========  ==========================================================
        lang      signature, for ``inertia``
        ========  ==========================================================
        c         ``void NAME_inertia(const double q[n], double out[n*n])``
        cpp       ``std::array<std::array<double, n>, n> inertia(const std::array<double, n>& q)``
        rust      ``pub fn inertia(q: &[f64; n]) -> [[f64; n]; n]``
        python    ``def inertia(q)``, which returns a NumPy array
        ========  ==========================================================

        For C this is only the definition, :meth:`generate` also writes the header.
        """
        if term not in _TERMS:
            raise ValueError(f"unknown term {term!r}, must be one of {list(_TERMS)}")
        if lang not in _LANGUAGES:
            raise ValueError(
                f"unknown language {lang!r}, must be one of {list(_LANGUAGES)}"
            )
        return _Writer(self, lang).function(term)

    def generate(
        self,
        path: str | Path = ".",
        lang: str = "c",
        terms: tuple[str, ...] | list[str] | None = None,
        overwrite: bool = False,
    ) -> list[Path]:
        """
        Write source files for the dynamic terms

        :param path: folder to write the files in, made if it does not exist
        :param lang: the language: ``"c"``, ``"cpp"``, ``"rust"`` or ``"python"``
        :param terms: the terms to write, defaults to all of them
        :param overwrite: replace files that already exist
        :returns: the files written
        :raises FileExistsError: if a file to be written exists and ``overwrite`` is
            False; nothing is written

        One file is written, named :attr:`name` with the extension for the
        language, except for C which has a header ``NAME.h`` and a source file
        ``NAME.c``.

        .. rubric:: Examples

        .. runblock:: pycon

            >>> import tempfile
            >>> import roboticstoolbox as rtb
            >>> cg = rtb.CodeGenerator(rtb.models.DH.TwoLink())
            >>> folder = tempfile.mkdtemp()
            >>> [file.name for file in cg.generate(folder, lang="c")]

        .. versionadded:: 1.7.0
        """
        if lang not in _LANGUAGES:
            raise ValueError(
                f"unknown language {lang!r}, must be one of {list(_LANGUAGES)}"
            )
        if terms is None:
            terms = tuple(_TERMS)
        for term in terms:
            if term not in _TERMS:
                raise ValueError(
                    f"unknown term {term!r}, must be one of {list(_TERMS)}"
                )

        folder = Path(path)
        files = [folder / (self.name + ext) for ext in _LANGUAGES[lang]]
        if not overwrite:
            for file in files:
                if file.exists():
                    raise FileExistsError(
                        f"{file} exists, pass overwrite=True to replace it"
                    )
        texts = _Writer(self, lang).files(terms)
        folder.mkdir(parents=True, exist_ok=True)
        for file, text in zip(files, texts):
            file.write_text(text)
        return files

    def compile(
        self,
        path: str | Path | None = None,
        terms: tuple[str, ...] | list[str] | None = None,
        cc: str | None = None,
        flags: tuple[str, ...] | list[str] = ("-O2",),
        overwrite: bool = False,
    ) -> CompiledDynamics:
        """
        Compile the C code and load it as Python functions

        :param path: folder for the C files and the shared library, defaults to a new
            temporary folder that is removed when the returned object is deleted (on
            Windows it stays, because a loaded library cannot be deleted)
        :param terms: the terms to compile, defaults to all of them
        :param cc: the C compiler, defaults to ``cc``, ``gcc`` or ``clang``, whichever
            is found first
        :param flags: extra options for the compiler
        :param overwrite: replace C files of the same name in ``path``
        :returns: one function for each term, and ``library``, the path of the shared
            library
        :raises RuntimeError: if there is no C compiler, or the code does not compile
        :raises FileExistsError: if the C files exist in ``path`` and ``overwrite``
            is False

        This is the Python counterpart of the MEX files that the MATLAB version
        builds.  Each function takes NumPy arrays of length n and returns a NumPy
        array, (n,n) for ``inertia`` and ``coriolis`` and (n,) for ``gravload`` and
        ``invdyn``, computed by the compiled code.

        .. rubric:: Examples

        .. runblock:: pycon

            >>> import roboticstoolbox as rtb
            >>> cg = rtb.CodeGenerator(rtb.models.DH.TwoLink())
            >>> fast = cg.compile()
            >>> fast.inertia([0.1, 0.2])

        .. rubric:: Notes

        - It needs a C compiler that takes the gcc-style options ``-shared -fPIC``,
          such as gcc or clang; MSVC is not supported.
        - The library's file name ends with a hash of the C code, the compiler and
          its options.  A process loads a library only once per file name, so a
          change to the code gives a new file that is loaded afresh, and the same code
          reuses the library already built.

        .. versionadded:: 1.7.0
        """
        if terms is None:
            terms = tuple(_TERMS)
        compiler = (
            cc or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        )
        if compiler is None:
            raise RuntimeError("no C compiler found: install gcc or clang, or pass cc=")

        temporary = path is None
        if path is None:
            folder = Path(tempfile.mkdtemp(prefix="rtb_"))
        else:
            folder = Path(path)
        try:
            library = self._build(folder, terms, compiler, list(flags), overwrite)
            dll = ctypes.CDLL(str(library))
        except BaseException:
            if temporary:
                shutil.rmtree(folder, ignore_errors=True)
            raise
        n = self.n
        pointer = ctypes.POINTER(ctypes.c_double)

        def wrap(term: str) -> Any:
            function = getattr(dll, f"{self.name}_{term}")
            nargs = len(_TERMS[term])
            function.argtypes = [pointer] * (nargs + 1)
            function.restype = None
            shape = (n, n) if term in ("inertia", "coriolis") else (n,)

            def call(*args: ArrayLike) -> NDArray:
                if len(args) != nargs:
                    raise TypeError(
                        f"{term}() takes {nargs} arguments, got {len(args)}"
                    )
                arrays = [np.ascontiguousarray(a, dtype=float).ravel() for a in args]
                if any(a.size != n for a in arrays):
                    raise ValueError(f"each argument must have {n} elements")
                out = np.zeros(shape)
                function(
                    *[a.ctypes.data_as(pointer) for a in arrays],
                    out.ctypes.data_as(pointer),
                )
                return out

            call.__name__ = term
            call.__doc__ = _DESCRIPTIONS[term] + ", compiled"
            return call

        compiled = CompiledDynamics(
            library=library, **{term: wrap(term) for term in terms}
        )
        if temporary:
            weakref.finalize(compiled, shutil.rmtree, str(folder), True)
        return compiled

    def _build(
        self,
        folder: Path,
        terms: tuple[str, ...] | list[str],
        compiler: str,
        flags: list[str],
        overwrite: bool,
    ) -> Path:
        """Write the C code in ``folder`` and build it, unless already built"""
        _, source = self.generate(folder, lang="c", terms=terms, overwrite=overwrite)
        key = "\0".join([compiler, *flags, source.read_text()])
        digest = hashlib.sha256(key.encode()).hexdigest()[:12]
        suffix = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
        library = folder / f"lib{self.name}_{digest}{suffix}"
        if library.exists():
            return library

        # build under another name, so a failed build leaves no library behind
        partial = folder / f".{library.name}.{os.getpid()}.tmp"
        command = [compiler, "-shared", "-fPIC", *flags, "-o", str(partial)]
        command.append(str(source))
        if sys.platform != "win32":
            command.append("-lm")
        # Bandit B603: no shell, and the command is the compiler the caller chose
        # with options and files that this method made
        result = subprocess.run(  # nosec B603
            command, check=False, capture_output=True, text=True
        )
        if result.returncode != 0:
            partial.unlink(missing_ok=True)
            raise RuntimeError(f"compiling {source} failed:\n{result.stderr}")
        os.replace(partial, library)
        return library


def _rust_printer() -> Any:
    """
    A Rust printer that keeps the parentheses of a sum within a product

    SymPy's own printer casts the factors of a product of real symbols to f64, and
    loses the parentheses around a factor that is a sum, so that ``x*(a + b)`` is
    printed as ``x*a + b``.  Here only the integer factors and terms are made
    floats, which is all that Rust needs, and the parentheses are kept.
    """
    sp = _import_sympy()
    from sympy.printing.codeprinter import CodePrinter
    from sympy.printing.rust import RustCodePrinter

    def tofloat(a: Any) -> Any:
        return sp.Float(a) if a.is_Integer and abs(a) != 1 else a

    class _RustCodePrinter(RustCodePrinter):
        def _print_Mul(self, expr: Any) -> str:
            args = [tofloat(a) for a in expr.args]
            return CodePrinter._print_Mul(self, sp.Mul(*args, evaluate=False))

        def _print_Add(self, expr: Any, order: Any = None) -> str:
            args = [sp.Float(a) if a.is_Integer else a for a in expr.args]
            return CodePrinter._print_Add(self, sp.Add(*args, evaluate=False), order)

    return _RustCodePrinter()


class _Writer:
    """Prints the symbolic terms of a CodeGenerator as source code"""

    def __init__(self, cg: CodeGenerator, lang: str):
        self.cg = cg
        self.lang = lang
        self.sp = _import_sympy()
        sp = self.sp
        self.printer = {
            "c": sp.ccode,
            "cpp": sp.cxxcode,
            "rust": _rust_printer().doprint,
            "python": sp.pycode,
        }[lang]

    def _print(self, expr: Any) -> str:
        sp = self.sp
        if self.lang == "rust" and expr.is_Number:
            # a bare integer is not an f64 in Rust
            return repr(float(expr))
        # print every constant with all the digits of a double, the printers
        # otherwise round to 15 significant digits
        floats = expr.atoms(sp.Float)
        if floats:
            expr = expr.xreplace({f: sp.Float(f, 17) for f in floats})
        return self.printer(expr)

    def _header(self, comment: str) -> str:
        robot = self.cg.robot
        lines = [
            f"Dynamics of the {self.cg.robot_name} robot, {self.cg.n} joints",
            "",
            "Generated by the Robotics Toolbox for Python, CodeGenerator.",
            "Joint friction is not included, and the gravity vector is",
            f"{[float(g) for g in np.asarray(robot.gravity, dtype=float)]}.",
            "Matrices are in row-major order.",
        ]
        prefix = comment + " " if comment else ""
        return "\n".join((prefix + line).rstrip() for line in lines)

    def _signature(self, term: str) -> str:
        n = self.cg.n
        args = _TERMS[term]
        matrix = term in ("inertia", "coriolis")
        if self.lang == "c":
            params = ", ".join(f"const double {a}[{n}]" for a in args)
            out = f"double out[{n * n}]" if matrix else f"double out[{n}]"
            return f"void {self.cg.name}_{term}({params}, {out})"
        elif self.lang == "cpp":
            vec = f"std::array<double, {n}>"
            ret = f"std::array<{vec}, {n}>" if matrix else vec
            params = ", ".join(f"const {vec}& {a}" for a in args)
            return f"inline {ret} {term}({params})"
        elif self.lang == "rust":
            ret = f"[[f64; {n}]; {n}]" if matrix else f"[f64; {n}]"
            params = ", ".join(f"{a}: &[f64; {n}]" for a in args)
            return f"pub fn {term}({params}) -> {ret}"
        else:
            return f"def {term}({', '.join(args)}):"

    def _body(self, term: str) -> list[str]:
        sp = self.sp
        cg = self.cg
        n = cg.n
        symbols = {"q": cg.q, "qd": cg.qd, "qdd": cg.qdd}

        # common subexpressions, found once for all the languages
        if term not in cg._cse:
            expr = getattr(cg, term)()
            if cg.prune:
                threshold = cg.prune
                expr = expr.applyfunc(lambda e: _prune(e, threshold))
            cg._cse[term] = sp.cse(expr, symbols=sp.numbered_symbols("x"))
        replacements, (reduced,) = cg._cse[term]
        used: set[Any] = set()
        for _, e in replacements:
            used |= e.free_symbols
        used |= reduced.free_symbols

        lines = []
        for arg in _TERMS[term]:
            for i, s in enumerate(symbols[arg]):
                if s in used:
                    lines.append(self._assign(str(s), f"{arg}[{i}]"))
        for s, e in replacements:
            lines.append(self._assign(str(s), self._print(e)))

        matrix = term in ("inertia", "coriolis")
        if self.lang == "c":
            for k, e in enumerate(reduced):
                lines.append(f"out[{k}] = {self._print(e)};")
        elif self.lang == "cpp":
            vec = f"std::array<double, {n}>"
            lines.append(
                f"std::array<{vec}, {n}> out{{}};" if matrix else f"{vec} out{{}};"
            )
            for k, e in enumerate(reduced):
                index = f"[{k // n}][{k % n}]" if matrix else f"[{k}]"
                lines.append(f"out{index} = {self._print(e)};")
            lines.append("return out;")
        else:
            values = [[self._print(e) for e in reduced.row(r)] for r in range(n)]
            if matrix:
                rows = [self._list(row) for row in values]
            else:
                rows = [v[0] for v in values]
            if self.lang == "python":
                lines.append(f"return np.array({self._list(rows, nl=True)})")
            else:
                lines.append(self._list(rows, nl=True))
        return lines

    def _assign(self, name: str, value: str) -> str:
        if self.lang in ("c", "cpp"):
            return f"const double {name} = {value};"
        elif self.lang == "rust":
            return f"let {name}: f64 = {value};"
        else:
            return f"{name} = {value}"

    def _list(self, items: list[str], nl: bool = False) -> str:
        left, right = "[", "]"
        if nl:
            return left + "\n" + "".join(f"    {i},\n" for i in items) + right
        return left + ", ".join(items) + right

    def function(self, term: str) -> str:
        indent = "    "
        doc = f"{_DESCRIPTIONS[term]}"
        body = "\n".join(
            indent + line for text in self._body(term) for line in text.split("\n")
        )
        sig = self._signature(term)
        if self.lang == "python":
            return f'{sig}\n{indent}"""{doc}"""\n{body}\n'
        elif self.lang == "rust":
            return f"/// {doc}\n#[allow(unused_variables, clippy::all)]\n{sig} {{\n{body}\n}}\n"
        else:
            return f"/* {doc} */\n{sig} {{\n{body}\n}}\n"

    def files(self, terms: tuple[str, ...] | list[str]) -> list[str]:
        functions = "\n".join(self.function(term) for term in terms)
        name = self.cg.name
        if self.lang == "c":
            guard = name.upper() + "_H"
            protos = "".join(
                f"/* {_DESCRIPTIONS[t]} */\n{self._signature(t)};\n" for t in terms
            )
            header = (
                f"/*\n{self._header(' *')}\n */\n\n"
                f"#ifndef {guard}\n#define {guard}\n\n"
                '#ifdef __cplusplus\nextern "C" {\n#endif\n\n'
                f"{protos}\n"
                "#ifdef __cplusplus\n}\n#endif\n\n"
                f"#endif /* {guard} */\n"
            )
            source = (
                f"/*\n{self._header(' *')}\n */\n\n"
                f'#include <math.h>\n#include "{name}.h"\n\n{functions}'
            )
            return [header, source]
        elif self.lang == "cpp":
            guard = name.upper() + "_HPP"
            header = (
                f"/*\n{self._header(' *')}\n */\n\n"
                f"#ifndef {guard}\n#define {guard}\n\n"
                "#include <array>\n#include <cmath>\n\n"
                f"namespace {name} {{\n\n{functions}\n}} // namespace {name}\n\n"
                f"#endif // {guard}\n"
            )
            return [header]
        elif self.lang == "rust":
            return [f"{self._header('//!')}\n\n{functions}"]
        else:
            return [
                f'"""\n{self._header("")}\n"""\n\nimport math\n\nimport numpy as np\n\n\n'
                + "\n\n".join(self.function(term) for term in terms)
            ]
