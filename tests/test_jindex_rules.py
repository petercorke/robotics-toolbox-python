"""
The rules for joint indices (``jindex``) of an ETS, as worked examples.

Each test is one example.  The rules are:

1. A joint's ``jindex`` is the slot of ``q`` that drives it.
2. Either no joint of an ETS has a ``jindex``, and they are numbered ``0..n-1`` in
   order (*implicit*), or every joint has one (*explicit*).  A mixture is an error.
3. Explicit indices must be unique.  They can be in any order, and can leave gaps.
4. ``q`` is indexed by ``jindex``, so it needs ``max(jindex) + 1`` entries.  A slot
   that no joint uses is ignored.
5. Concatenating implicit sequences renumbers: the result is implicit.
"""

import numpy.testing as nt
import pytest
from spatialmath import SE3

from roboticstoolbox import ET


def jindices(ets):
    return [int(i) for i in ets.jindices]


# ---------------------------------------------------------------------------
# a single sequence


def test_implicit_numbering():
    e = ET.Rz() * ET.Rz()  # implicitly numbered 0, 1
    assert jindices(e) == [0, 1]


def test_explicit_numbering():
    e = ET.Rz(jindex=0) * ET.Rz(jindex=1)  # explicitly numbered 0, 1
    assert jindices(e) == [0, 1]


def test_explicit_numbering_reversed():
    # explicitly numbered 1, 0: q[1] drives the first joint, q[0] the second
    e = ET.Rz(jindex=1) * ET.tx(1) * ET.Rz(jindex=0)
    assert jindices(e) == [1, 0]

    q = [0.3, 0.7]
    expected = SE3.Rz(q[1]) * SE3.Tx(1) * SE3.Rz(q[0])
    nt.assert_array_almost_equal(e.fkine(q).A, expected.A)


def test_duplicate_is_disallowed():
    with pytest.raises(ValueError, match="more than one joint"):
        ET.Rz(jindex=0) * ET.Rz(jindex=0)


def test_gap_leaves_unused_slots_of_q():
    e = ET.Rz(jindex=0) * ET.tx(1) * ET.Rz(jindex=4)
    assert jindices(e) == [0, 4]

    # slots 1, 2 and 3 belong to no joint here, and are ignored
    q = [0.3, 111, 222, 333, 0.7]
    expected = SE3.Rz(q[0]) * SE3.Tx(1) * SE3.Rz(q[4])
    nt.assert_array_almost_equal(e.fkine(q).A, expected.A)


def test_mixture_of_implicit_and_explicit_is_disallowed():
    with pytest.raises(ValueError, match="some joints but not others"):
        ET.Rz(jindex=0) * ET.Rz()


def test_constants_have_no_jindex():
    # only joints are numbered, so constants can go anywhere
    e = ET.Rz(jindex=1) * ET.Rz(jindex=0)
    assert jindices(e.inv() * ET.tx(1)) == [0, 1]


# ---------------------------------------------------------------------------
# concatenation


def test_concatenate_implicit():
    e1 = ET.Rz() * ET.Rz()
    e2 = ET.Rz() * ET.Rz()
    e3 = e1 * e2  # allowed: [0, 1, 2, 3], len(q) == 4
    assert jindices(e3) == [0, 1, 2, 3]

    # the operands are not changed
    assert jindices(e1) == [0, 1]
    assert jindices(e2) == [0, 1]

    # the result is implicit too, so it can be concatenated again
    assert jindices(e3 * (ET.Rz() * ET.Rz())) == [0, 1, 2, 3, 4, 5]

    q = [0.1, 0.2, 0.3, 0.4]
    nt.assert_array_almost_equal(e3.fkine(q).A, SE3.Rz(sum(q)).A)


def test_concatenate_explicit_with_a_clash():
    e1 = ET.Rz(jindex=0) * ET.Rz(jindex=1)
    e2 = ET.Rz(jindex=0) * ET.Rz(jindex=1)
    with pytest.raises(ValueError, match=r"\[0, 1\] used by more than one joint"):
        e1 * e2  # not allowed


def test_concatenate_explicit_without_a_clash():
    e1 = ET.Rz(jindex=0) * ET.Rz(jindex=1)
    e2 = ET.Rz(jindex=4) * ET.Rz(jindex=3)
    e3 = e1 * e2  # allowed: [0, 1, 4, 3], len(q) == 5
    assert jindices(e3) == [0, 1, 4, 3]

    # q[2] belongs to no joint.  The third joint is driven by q[4], the fourth by q[3]
    q = [0.1, 0.2, 999, 0.4, 0.5]
    nt.assert_array_almost_equal(e3.fkine(q).A, SE3.Rz(0.1 + 0.2 + 0.5 + 0.4).A)


def test_concatenate_implicit_with_explicit_is_disallowed():
    implicit = ET.Rz() * ET.Rz()
    explicit = ET.Rz(jindex=2) * ET.Rz(jindex=3)
    with pytest.raises(ValueError, match="some joints but not others"):
        implicit * explicit
    with pytest.raises(ValueError, match="some joints but not others"):
        explicit * implicit
