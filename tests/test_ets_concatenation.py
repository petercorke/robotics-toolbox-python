"""Joint-index provenance in concatenated standalone ETS chains."""

import numpy.testing as nt
import pytest

from roboticstoolbox import ET, ET2, ETS, ETS2


@pytest.fixture(params=[(ET, ETS, "Rz"), (ET2, ETS2, "R")])
def transforms(request):
    et, ets, rotation = request.param
    return getattr(et, rotation), et.tx, ets


def test_compose_auto_indexed_chains_in_joint_order(transforms):
    rotate, translate, ets = transforms
    left = ets([rotate(), translate(1.0)])
    right = ets([translate()])
    q = [0.35, 0.8]
    expected = left.fkine(q[:1]) * right.fkine(q[1:])

    for result in (left * right, ets([left, right]), left + right):
        nt.assert_array_equal(result.jindices, [0, 1])
        nt.assert_allclose(result.fkine(q).A, expected.A)

    nt.assert_array_equal(left.jindices, [0])
    nt.assert_array_equal(right.jindices, [0])


def test_auto_indexing_survives_repeated_composition(transforms):
    rotate, translate, ets = transforms
    left = rotate() * ets([translate(1.0), rotate()])
    result = left * ets([translate(0.5)]) * ets([translate()])
    nt.assert_array_equal(result.jindices, [0, 1, 2])
    direct = ets([rotate(), translate(1.0), rotate(), translate(0.5), translate()])
    q = [0.3, -0.1, 0.9]
    nt.assert_allclose(result.fkine(q).A, direct.fkine(q).A)


@pytest.mark.parametrize("indices", [(4, 2), (0, 0)])
def test_compose_preserves_explicit_joint_mapping(transforms, indices):
    rotate, translate, ets = transforms
    i, j = indices
    left = ets([rotate(jindex=i)])
    right = ets([translate(jindex=j)])
    result = left * right
    q = [0.35] if i == j else [0.35, 0.8]
    expected = left.fkine(q[:1]) * right.fkine(q[-1:])

    nt.assert_array_equal(result.jindices, [i, j])
    nt.assert_allclose(result.fkine(q).A, expected.A)


def test_legacy_explicit_prefix_is_not_renumbered(transforms):
    rotate, translate, ets = transforms
    left = ets([rotate()])
    right = ets([rotate(jindex=0), translate()])
    nt.assert_array_equal((left * right).jindices, [0, 0, 1])
