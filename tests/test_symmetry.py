"""IBZ regression tests with translations, spin colours and real harmonics."""

from types import SimpleNamespace as NS
import numpy as np
import pytest

from gpucohp.analysis import Analysis, EnergyGrid, Pair
from gpucohp.sph import real_ylm
from gpucohp.structure import Structure
from gpucohp.symmetry import ao_transform, operations, orbital_rotation, expand, stars


@pytest.mark.parametrize("ell", range(4))
def test_shell(ell):
    rot = np.array([[0, 1, 0], [0, 0, -1], [1, 0, 0]])
    rng = np.random.default_rng(22)
    vecs = rng.standard_normal((24, 3))
    d = orbital_rotation(ell, rot)
    np.testing.assert_allclose(d @ d.T, np.eye(2 * ell + 1), atol=2e-14)
    np.testing.assert_allclose(real_ylm(ell, vecs) @ d.T, real_ylm(ell, vecs @ rot.T), atol=2e-14)


def test_boundary_phase():
    # A half translation swaps sites, but only the second site crosses a face.
    st = Structure(np.eye(3), ["He"], [2], [[0, 0, 0], [0.5, 0, 0]])
    basis = NS(atom_slices=[slice(0, 1), slice(1, 2)], l=np.array([0, 0]), nbasis=2)
    op = (np.eye(3), np.array([1, 0]), np.array([[0, 0, 0], [1, 0, 0]]))
    u = ao_transform(st, basis, op, np.array([0.25, 0, 0])).toarray()
    np.testing.assert_allclose(u, [[0, -1j], [1, 0]], atol=1e-14)


def test_magnetic_operations():
    st = Structure(np.eye(3), ["He"], [2], [[0.2, 0, 0], [0.8, 0, 0]])
    group = list(operations(st, [1.0, -1.0], 1e-6))
    assert all(list(op[1]) == [0, 1] for op in group)


def test_reject_incomplete():
    with pytest.raises(ValueError, match="mismatch"):
        list(stars(np.zeros((1, 3)), [1.0], [2, 1, 1], [(np.eye(3), None, None)]))


def test_time_reversal_and_integral():
    eye = np.eye(2, dtype=complex)
    basis = NS(atom_slices=[slice(0, 1), slice(1, 2)], nbasis=2, l=np.zeros(2, int))
    st = Structure(np.eye(3), ["He"], [2], [[0, 0, 0], [0.5, 0, 0]])
    wav = NS(
        kpoints=np.array([[0.25, 0, 0]]),
        nkpts=1,
        nspin=1,
        occ=np.array([[[1, 0]]]),
        eig=np.array([[[-2.0, 1.0]]]),
        efermi=0.0,
    )
    c = np.array([[1, 1], [1j, -1j]]) / np.sqrt(2)
    h = c @ np.diag([-2.0, 1.0]) @ c.conj().T
    result = dict(C1=c, C2=c, Cn=c, H2=h, S=eye, Oorth=eye)
    eng = NS(st=st, basis=basis, results=[[result]], kweights=np.ones(1), wav=wav, Nb=2, device="cpu")
    view = expand(eng, [2, 1, 1], [(np.eye(3), np.arange(2), np.zeros((2, 3)))])
    assert view.wav.nkpts == 2 and wav.nkpts == 1
    np.testing.assert_allclose(view.results[0][1]["H2"], h.conj())
    pairs = [Pair(i + 1, 0, 1, (i, 0, 0), 0.5, True) for i in [0, 1]]
    an = Analysis(view, st, basis, pairs, EnergyGrid(-4, 2, 32, 0.0), 0.1)
    fast = an.icohp(0)
    curves = an.bonding("cohp", 0)
    np.testing.assert_allclose(fast["at_ef"], [0.0, -1.5], atol=1e-12)
    np.testing.assert_allclose(fast["at_ef"], curves["at_ef"], atol=1e-12)
    np.testing.assert_allclose(fast["orb_at_ef"], curves["orb_at_ef"], atol=1e-12)
    an.use_tetrahedra((1.0, np.array([[0, 0, 0, 0]]), np.ones(1)))
    np.testing.assert_allclose(an.icohp(0)["at_ef"], [0.0, -1.5], atol=1e-12)


def test_translated_self_pair_shift():
    # The N=2 image aliases the origin on this two-point grid. N=1 does not.
    basis = NS(atom_slices=[slice(0, 1)], nbasis=1)
    wav = NS(
        nkpts=2, nspin=1, kpoints=np.array([[0.0, 0, 0], [0.5, 0, 0]]), eig=-np.ones((1, 2, 1)), efermi=0.0
    )
    state = dict(C2=np.eye(1, dtype=complex), H2=np.zeros((1, 1), complex))
    eng = NS(results=[[state, state]], kweights=np.array([0.5, 0.5]), wav=wav, Nb=1, device="cpu")
    pairs = [Pair(i, 0, 0, (i, 0, 0), float(i), False) for i in [1, 2]]
    an = Analysis(eng, None, basis, pairs, EnergyGrid(-2, 2, 32, 0.0), 0.1)
    np.testing.assert_allclose(an.icohp(0, identity_shift=10.0)["at_ef"], [0.0, 20.0], atol=1e-12)


def test_vasp_auto_folded_ism_zero(tmp_path):
    from gpucohp.symmetry import expand_vasp

    xml = tmp_path / "vasprun.xml"
    xml.write_text(
        '<modeling><kpoints><generation><v name="divisions">3 1 1</v></generation></kpoints>'
        '<parameters><i name="ISYM">0</i></parameters></modeling>'
    )
    wav = NS(
        kpoints=np.array([[0.0, 0.0, 0.0], [1 / 3, 0.0, 0.0]]),
        nkpts=2,
        nspin=1,
        occ=np.ones((1, 2, 1)),
        eig=np.zeros((1, 2, 1)),
    )
    r = {key: np.array([[1 + 2j]]) for key in ("C1", "C2", "Cn", "S", "H2", "Oorth")}
    eng = NS(wav=wav, kweights=np.array([1 / 3, 2 / 3]), results=[[r, r]])
    view = expand_vasp(eng, xml, automatic=True)
    np.testing.assert_allclose(view.wav.kpoints[:, 0], [0.0, 1 / 3, -1 / 3])
    np.testing.assert_allclose(view.results[0][2]["C2"], [[1 - 2j]])
    np.testing.assert_allclose(view.kweights, [1 / 3] * 3)


def test_vasp_rejects_soc(tmp_path):
    from gpucohp.symmetry import expand_vasp

    xml = tmp_path / "vasprun.xml"
    xml.write_text(
        '<modeling><kpoints><generation><v name="divisions">2 1 1</v></generation></kpoints>'
        '<parameters><i name="ISYM">0</i><i name="LSORBIT">T</i></parameters></modeling>'
    )
    wav = NS(kpoints=np.array([[0.25, 0.0, 0.0]]), nkpts=1, nspin=1, occ=np.ones((1, 1, 1)), eig=np.zeros((1, 1, 1)))
    eng = NS(wav=wav, kweights=np.array([1.0]), results=[[{}]])
    with pytest.raises(ValueError, match="collinear spin without SOC"):
        expand_vasp(eng, xml, automatic=True)


def test_vasp_ispin2_empty_magmom_fallback(tmp_path):
    from gpucohp.symmetry import expand_vasp

    xml = tmp_path / "vasprun.xml"
    xml.write_text(
        '<modeling><kpoints><generation><v name="divisions">2 1 1</v></generation></kpoints>'
        '<parameters><i name="ISYM">2</i><v name="MAGMOM"></v></parameters></modeling>'
    )
    st = Structure(np.eye(3) * 3.0, ["He"], [1], [[0.0, 0.0, 0.0]])
    basis = NS(atom_slices=[slice(0, 1)], l=np.array([0]), nbasis=1)
    wav = NS(
        kpoints=np.array([[0.25, 0.0, 0.0]]),
        nkpts=1,
        nspin=2,
        occ=np.ones((2, 1, 1)),
        eig=np.zeros((2, 1, 1)),
    )
    r = {key: np.array([[1.0 + 0j]]) for key in ("C1", "C2", "Cn", "S", "H2", "Oorth")}
    eng = NS(st=st, basis=basis, wav=wav, kweights=np.array([1.0]), results=[[r], [r]])
    view = expand_vasp(eng, xml, automatic=True)
    assert view.wav.nkpts == 2
    np.testing.assert_allclose(view.kweights, [0.5, 0.5])
