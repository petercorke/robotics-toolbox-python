Code generation
===============

The dynamic terms of a manipulator, the inertia matrix :math:`\mathbf{M}(\mathbf{q})`, the Coriolis and centripetal matrix :math:`\mathbf{C}(\mathbf{q}, \dot{\mathbf{q}})` and the gravity load :math:`\mathbf{g}(\mathbf{q})`, are normally computed by calling the recursive Newton-Euler algorithm many times.  A :py:class:`~roboticstoolbox.tools.codegen.CodeGenerator` evaluates that algorithm once with symbolic joint coordinates, using SymPy, and writes each term out as a function in C, C++, Rust or Python.  The generated code needs no Toolbox at run time, so it can go into an embedded controller or a simulator.

.. runblock:: pycon

    >>> import roboticstoolbox as rtb
    >>> cg = rtb.CodeGenerator(rtb.models.DH.TwoLink())
    >>> print(cg.code("inertia", "c"))

The terms are computed in the same way as the Toolbox's numerical ``inertia``, ``coriolis`` and ``gravload``, so they agree to within rounding.  Joint friction is left out, and the inertial parameters and the gravity vector become constants in the code.  This follows the ``@CodeGenerator`` class of the MATLAB version of the Toolbox.

SymPy is needed, ``pip install roboticstoolbox-python[ik]``.  For a six-axis robot the terms take a few minutes to compute, most of it for the Coriolis matrix.

.. autoclass:: roboticstoolbox.tools.codegen.CodeGenerator
   :members: inertia, coriolis, gravload, invdyn, code, generate
