"""
Facade for the _fknm_c C++ extension (FK, Jacobian, Hessian, IK, ET ops).

Tries to import from the compiled extension.  When unavailable (Pyodide
without a WASM build, CI forcing the Python path, etc.) pure-Python
implementations are used for ETS evaluation functions.  IK C solvers and
visualisation helpers require the extension and raise at call time when absent.
The IK C solvers also raise for a sequence that has no compiled handle, which is one
with a SymPy parameter or a joint with an offset; use the ``ikine_XX`` solvers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from spatialmath import SE3
from spatialmath.base import getmatrix, getvector, tr2jac, verifymatrix

try:
    from roboticstoolbox._fknm_c import (
        ET_T as _c_ET_T,
    )
    from roboticstoolbox._fknm_c import (
        Angle_Axis as _c_Angle_Axis,
    )
    from roboticstoolbox._fknm_c import (
        ET_init as _c_ET_init,
    )
    from roboticstoolbox._fknm_c import (
        ET_update as _c_ET_update,
    )
    from roboticstoolbox._fknm_c import (
        ETS_fkine as _c_ETS_fkine,
    )
    from roboticstoolbox._fknm_c import (
        ETS_hessian0 as _c_ETS_hessian0,
    )
    from roboticstoolbox._fknm_c import (
        ETS_hessiane as _c_ETS_hessiane,
    )
    from roboticstoolbox._fknm_c import (
        ETS_init as _c_ETS_init,
    )
    from roboticstoolbox._fknm_c import (
        ETS_jacob0 as _c_ETS_jacob0,
    )
    from roboticstoolbox._fknm_c import (
        ETS_jacobe as _c_ETS_jacobe,
    )
    from roboticstoolbox._fknm_c import (
        IK_GN_c as _c_IK_GN_c,
    )
    from roboticstoolbox._fknm_c import (
        IK_LM_c as _c_IK_LM_c,
    )
    from roboticstoolbox._fknm_c import (
        IK_NR_c as _c_IK_NR_c,
    )
    from roboticstoolbox._fknm_c import (
        Robot_link_T as _c_Robot_link_T,
    )
    from roboticstoolbox._fknm_c import (
        r2q as _c_r2q,
    )

    _C_AVAILABLE = True
except ImportError:
    _C_AVAILABLE = False


def _is_symbolic(q: Any) -> bool:
    """True when q contains SymPy symbols (object dtype array)."""
    if q is None:
        return False
    return np.asarray(q).dtype == object


# ---------------------------------------------------------------------------
# Pure-Python implementations (used when C is absent or q is symbolic)
# ---------------------------------------------------------------------------


def _python_fkine(data: Any, q: Any, base: Any, tool: Any, include_base: Any) -> Any:
    q = getmatrix(q, (None, None))
    l, _ = q.shape

    if isinstance(tool, SE3):
        tool = np.array(tool.A)
    if isinstance(base, SE3):
        base = np.array(base.A)

    if base is None or np.array_equal(base, np.eye(3)):
        bases = None
    else:
        bases = base

    if tool is None or np.array_equal(tool, np.eye(3)):
        tools = None
    else:
        tools = tool

    T: Any
    if l > 1:
        T = np.zeros((l, 4, 4), dtype=object)
    else:
        T = np.zeros((4, 4), dtype=object)

    for k, qk in enumerate(q):
        if len(data) == 0:
            # an empty ETS is the identity, as it is in the compiled code
            Tk = np.eye(4)
        else:
            link = data[-1]
            jindex = 0 if link.jindex is None and link.isjoint else link.jindex
            Tk = link.A(qk[jindex])

        if tools is not None:
            Tk = Tk @ tools

        for i in range(len(data) - 2, -1, -1):
            link = data[i]
            jindex = 0 if link.jindex is None and link.isjoint else link.jindex
            A = link.A(qk[jindex])
            if A is not None:
                Tk = A @ Tk

        if include_base and bases is not None:
            Tk = bases @ Tk

        if l > 1:
            T[k, :, :] = Tk
        else:
            T = Tk

    if isinstance(T, np.ndarray) and T.dtype == object:
        try:
            T = T.astype(float)
        except (TypeError, ValueError):
            pass  # symbolic elements — keep as object
    return T


def _python_jacob0(data: Any, n: Any, q: Any, tool: Any) -> Any:
    if tool is None:
        tools = np.eye(4)
    elif isinstance(tool, SE3):
        tools = np.array(tool.A)
    else:
        tools = np.asarray(tool)

    q = getvector(q, None)
    T = _python_fkine(data, q, None, None, False) @ tools

    U = np.eye(4)
    j = 0
    J = np.zeros((6, n), dtype="object")
    zero = np.array([0, 0, 0])
    end = data[-1]

    for link in data:
        jindex = 0 if link.jindex is None and link.isjoint else link.jindex

        if link.isjoint:
            U = U @ link.A(q[jindex])

            if link == end:
                U = U @ tools

            Tu = SE3(U, check=False).inv().A @ T
            n_vec = U[:3, 0]
            o = U[:3, 1]
            a = U[:3, 2]
            x = Tu[0, 3]
            y = Tu[1, 3]
            z = Tu[2, 3]

            if link.kind == "Rz":
                J[:3, j] = (o * x) - (n_vec * y)
                J[3:, j] = a
            elif link.kind == "Ry":
                J[:3, j] = (n_vec * z) - (a * x)
                J[3:, j] = o
            elif link.kind == "Rx":
                J[:3, j] = (a * y) - (o * z)
                J[3:, j] = n_vec
            elif link.kind == "tx":
                J[:3, j] = n_vec
                J[3:, j] = zero
            elif link.kind == "ty":
                J[:3, j] = o
                J[3:, j] = zero
            elif link.kind == "tz":
                J[:3, j] = a
                J[3:, j] = zero

            if link.isflip:
                J[:, j] = -J[:, j]

            j += 1
        else:
            A = link.A()
            if A is not None:
                U = U @ A

    try:
        return J.astype(float)
    except (TypeError, ValueError):
        return J  # symbolic elements — keep as object


def _python_jacobe(data: Any, n: Any, q: Any, tool: Any) -> Any:
    T = _python_fkine(data, q, None, tool, False)
    return tr2jac(T.T) @ _python_jacob0(data, n, q, tool)


def _python_hessian(J: Any) -> Any:
    def cross(a: Any, b: Any) -> Any:
        return np.array(
            [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
        )

    n = J.shape[1]
    H = np.zeros((n, 6, n))
    for j in range(n):
        for i in range(j, n):
            H[j, :3, i] = cross(J[3:, j], J[:3, i])
            H[j, 3:, i] = cross(J[3:, j], J[3:, i])
            if i != j:
                H[i, :3, j] = H[j, :3, i]
    return H


# ---------------------------------------------------------------------------
# Public facade: ETS operations
# ---------------------------------------------------------------------------


def ETS_init(fknm_data: Any, n: Any, m: Any) -> Any:
    """Create the C++ ETS handle; returns None when C is absent or any ET is symbolic."""
    if _C_AVAILABLE and all(h is not None for h in fknm_data):
        return _c_ETS_init(fknm_data, n, m)
    return None


def _to_q_array(q: Any) -> np.ndarray:
    """Convert q to C-contiguous float64 ndarray; raises TypeError for non-numeric."""
    try:
        return np.ascontiguousarray(q, dtype=float)
    except (ValueError, TypeError):
        raise TypeError(f"q must be numeric, not {type(q).__name__}")


def _to_f_array(x: Any) -> Any:
    """Convert SE3 or ndarray to float64 ndarray; pass through None."""
    if x is None:
        return None
    if isinstance(x, SE3):
        return np.asarray(x.A, dtype=float)
    return np.asarray(x, dtype=float)


def ETS_fkine(
    fknm: Any, q: Any, base: Any, tool: Any, include_base: Any, _data: Any = None
) -> Any:
    if fknm is not None and not _is_symbolic(q):
        return _c_ETS_fkine(
            fknm, _to_q_array(q),
            _to_f_array(base), _to_f_array(tool), include_base,
        )
    return _python_fkine(_data, q, base, tool, include_base)


def ETS_jacob0(fknm: Any, q: Any, tool: Any, _data: Any = None, _n: Any = None) -> Any:
    if fknm is not None and not _is_symbolic(q):
        return _c_ETS_jacob0(fknm, _to_q_array(q), _to_f_array(tool))
    return _python_jacob0(_data, _n, q, tool)


def ETS_jacobe(fknm: Any, q: Any, tool: Any, _data: Any = None, _n: Any = None) -> Any:
    if fknm is not None and not _is_symbolic(q):
        return _c_ETS_jacobe(fknm, _to_q_array(q), _to_f_array(tool))
    return _python_jacobe(_data, _n, q, tool)


def ETS_hessian0(
    fknm: Any, q: Any, J0: Any, tool: Any, _data: Any = None, _n: Any = None
) -> Any:
    if fknm is not None and not _is_symbolic(q) and not _is_symbolic(J0):
        return _c_ETS_hessian0(fknm, _to_q_array(q), J0, _to_f_array(tool))
    if J0 is None:
        if q is None:
            raise ValueError("Either J0 or q must be provided")
        q = getvector(q, None)
        J0 = _python_jacob0(_data, _n, q, tool)
    else:
        verifymatrix(J0, (6, _n))
    return _python_hessian(J0)


def ETS_hessiane(
    fknm: Any, q: Any, Je: Any, tool: Any, _data: Any = None, _n: Any = None
) -> Any:
    if fknm is not None and not _is_symbolic(q) and not _is_symbolic(Je):
        return _c_ETS_hessiane(fknm, _to_q_array(q), Je, _to_f_array(tool))
    if Je is None:
        if q is None:
            raise ValueError("Either Je or q must be provided")
        q = getvector(q, None)
        Je = _python_jacobe(_data, _n, q, tool)
    else:
        verifymatrix(Je, (6, _n))
    return _python_hessian(Je)


# ---------------------------------------------------------------------------
# Public facade: IK (C only — Python IK lives at a higher level)
# ---------------------------------------------------------------------------


def _ik_args_se3(args: Any) -> Any:
    """Convert Tep (first positional arg) from SE3 to ndarray if needed."""
    if not args:
        return args
    tep = args[0]
    if isinstance(tep, SE3):
        tep = np.asarray(tep.A, dtype=float)
    return (tep,) + args[1:]


def IK_NR_c(fknm: Any, *args: Any, **kwargs: Any) -> Any:
    if fknm is None:
        raise RuntimeError(
            "ik_NR requires the compiled code, which is missing or cannot be used "
            "for a sequence with a SymPy parameter or a joint with an offset; "
            "use ikine_NR for the Python solver"
        )
    return _c_IK_NR_c(fknm, *_ik_args_se3(args), **kwargs)


def IK_GN_c(fknm: Any, *args: Any, **kwargs: Any) -> Any:
    if fknm is None:
        raise RuntimeError(
            "ik_GN requires the compiled code, which is missing or cannot be used "
            "for a sequence with a SymPy parameter or a joint with an offset; "
            "use ikine_GN for the Python solver"
        )
    return _c_IK_GN_c(fknm, *_ik_args_se3(args), **kwargs)


def IK_LM_c(fknm: Any, *args: Any, **kwargs: Any) -> Any:
    if fknm is None:
        raise RuntimeError(
            "ik_LM requires the compiled code, which is missing or cannot be used "
            "for a sequence with a SymPy parameter or a joint with an offset; "
            "use ikine_LM for the Python solver"
        )
    return _c_IK_LM_c(fknm, *_ik_args_se3(args), **kwargs)


# ---------------------------------------------------------------------------
# Public facade: ET operations
# ---------------------------------------------------------------------------


def ET_init(*args: Any) -> Any:
    """Create a C ET handle; returns None when C extension is absent or inputs are symbolic."""
    if _C_AVAILABLE:
        try:
            return _c_ET_init(*args)
        except TypeError:
            return None  # symbolic T matrix (object dtype) — use Python path
    return None


def ET_T(et_handle: Any, q: Any) -> Any:
    """Evaluate an ET at q via C.  Raises TypeError when C absent so ET.A() falls back."""
    if et_handle is None:
        raise TypeError("_fknm_c not available")
    return _c_ET_T(et_handle, q)


def ET_update(et_handle: Any, *args: Any) -> None:
    """Update a C ET handle in-place; no-op when handle is None or inputs are symbolic."""
    if et_handle is not None:
        try:
            _c_ET_update(et_handle, *args)
        except TypeError:
            pass  # symbolic qlim or T matrix — C handle left unchanged


# ---------------------------------------------------------------------------
# Public facade: misc helpers
# ---------------------------------------------------------------------------


def Angle_Axis(T: Any, Td: Any) -> Any:
    """C angle-axis error; raises when C absent (p_servo.angle_axis has a Python fallback)."""
    if not _C_AVAILABLE:
        raise RuntimeError("_fknm_c not available")
    return _c_Angle_Axis(T, Td)


def Robot_link_T(
    link_ets: Any, link_scene_nodes: Any, q0: Any, q: Any, _data: Any = None
) -> None:
    """
    Update the scene-node transform of every link of a robot

    :param link_ets: the compiled ETS handle of each link, used by the C path
    :param link_scene_nodes: the scene-node transform (4x4 array) of each link,
        updated in place
    :param q0: the robot's joint coordinates, used if ``q`` is None
    :param q: joint coordinates, or None
    :param _data: the ``ETS.data`` of each link, used by the Python path

    The scene-node transforms place the collision and visual geometry of the
    links, so the Python path must update them as well as the C path: leaving
    them stale makes collision checking and distance queries wrong.
    """
    if _C_AVAILABLE:
        _c_Robot_link_T(link_ets, link_scene_nodes, q0, q)
        return

    if _data is None:
        raise ValueError("_data is required when the compiled extension is absent")

    # one row, which also copes with the empty q of a gripper with no joints
    q = np.asarray(q0 if q is None else q, dtype=float).reshape(1, -1)
    for data, T in zip(_data, link_scene_nodes):
        T[:] = _python_fkine(data, q, None, None, False)


def r2q(R: Any) -> Any:
    """Convert rotation matrix to quaternion via C; raises when C absent."""
    if not _C_AVAILABLE:
        raise RuntimeError("_fknm_c not available")
    return _c_r2q(R)
