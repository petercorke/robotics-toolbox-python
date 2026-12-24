Code generation
===============

The dynamic terms of a manipulator, the inertia matrix :math:`\mathbf{M}(\mathbf{q})`, the Coriolis and centripetal matrix :math:`\mathbf{C}(\mathbf{q}, \dot{\mathbf{q}})` and the gravity load :math:`\mathbf{g}(\mathbf{q})`, are normally computed by calling the recursive Newton-Euler algorithm many times.  A :py:class:`~roboticstoolbox.tools.codegen.CodeGenerator` evaluates that algorithm once with symbolic joint coordinates, using SymPy, and writes each term out as a function in C, C++, Rust or Python.  The generated code needs no Toolbox at run time, so it can go into an embedded controller or a simulator.

.. runblock:: pycon

    >>> import roboticstoolbox as rtb
    >>> cg = rtb.CodeGenerator(rtb.models.DH.TwoLink())
    >>> print(cg.code("inertia", "c"))

The terms are computed in the same way as the Toolbox's numerical ``inertia``, ``coriolis`` and ``gravload``, so they agree to within rounding.  Joint friction is left out, and the inertial parameters and the gravity vector become constants in the code.  This follows the ``@CodeGenerator`` class of the MATLAB version of the Toolbox.

Twists and joint offsets that are multiples of :math:`\pi/12`, such as :math:`\pm\pi/2`, are made exact first, so that no terms like :math:`\cos(\pi/2) = 6 \times 10^{-17}` reach the code, and any coefficient smaller than ``prune`` (default :math:`10^{-12}`) times the largest one in its expression is removed.

``generate()`` writes the files into a folder you name, and does not replace a file that is already there unless you pass ``overwrite=True``.  ``compile()`` builds the C code into a shared library with gcc or clang and returns Python functions that call it, like the MEX files of the MATLAB version.  With no folder it builds in a temporary one, which is removed when the returned object is deleted.

.. code-block:: python

    cg = rtb.CodeGenerator(rtb.models.DH.Puma560())
    fast = cg.compile()
    fast.inertia(q)  # the same as puma.inertia(q), computed by the compiled code

The notebook `codegen.ipynb <https://github.com/petercorke/robotics-toolbox-python/blob/main/docs/notebooks/codegen.ipynb>`_ shows it working.

SymPy is needed, ``pip install roboticstoolbox-python[ik]``.  For a six-axis robot such as the Puma 560 the terms take about 10 seconds to compute.

.. autoclass:: roboticstoolbox.tools.codegen.CodeGenerator
   :members: inertia, coriolis, gravload, invdyn, code, generate, compile

.. autoclass:: roboticstoolbox.tools.codegen.CompiledDynamics
