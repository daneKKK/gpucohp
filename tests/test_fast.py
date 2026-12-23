"""Device comparisons on CPU tensors, exact record layouts, and batch CLI behavior."""

from types import SimpleNamespace as NS
import pytest
import numpy as np
import torch
from gpucohp.device_overlap import DeviceOverlap
from gpucohp.structure import Structure
from gpucohp.twocenter import TwoCenterOverlap, RadialFTTable
from gpucohp.wavecar import Wavecar
from gpucohp.sph import real_ylm


def test_bounded_potcar_block():
    from gpucohp.potcar import _floats

    txt = " .423D+04-0.50d-8  7 8 -1.2 1e-7\n1.23 41\n"
    for n in (0, 2, 4, 8, 10):
        np.testing.assert_equal(_floats(txt, n), _floats(txt)[:n])


@pytest.mark.parametrize("ell", range(4))
def test_terminating_series(ell):
    import math
    from scipy.special import gammaln, hyp2f1
    from gpucohp.sto import _prim_ft

    for n in range(max(1, ell), 13):
        a = 2.3
        q = np.r_[0.0, np.geomspace(1e-8, 400.0, 128)]
        s = n + ell + 2
        pref = math.sqrt(math.pi) * math.exp(gammaln(s) - gammaln(ell + 1.5)) / 2 ** (ell + 1) / a**s
        ref = pref * q**ell * hyp2f1(s / 2.0, (s + 1) / 2.0, ell + 1.5, -((q / a) ** 2))
        np.testing.assert_allclose(_prim_ft(n, ell, a, q), ref, atol=1e-13 * np.max(abs(ref)), rtol=3e-12)


@pytest.mark.parametrize("order", [4, 5, 6])
def test_high_harmonics(order):
    vec = np.random.default_rng(135).standard_normal((240, 3))
    vec[:2] = [[0, 0, -1], [0, 0, 1]]
    vec[2:102, :2] = 0  # many lengths for which z * (1 / z) rounds below one
    np.testing.assert_allclose(real_ylm(order, torch.tensor(vec)).numpy(), real_ylm(order, vec), atol=1e-13)


def test_packed_overlap():
    st = Structure(
        np.array([[4.0, 0.0, 0.0], [0.7, 3.9, 0.2], [0.1, 0.5, 4.1]]),
        ["A", "B"],
        [2, 1],
        [[0, 0, 0], [1.0, 2.0, 1.0], [2.0, 0.2, 2.0]],
    )
    basis = NS(
        nbasis=22,
        atom_slices=[slice(0, 9), slice(9, 18), slice(18, 22)],
        iradial=np.repeat([0, 1, 2, 0, 1, 2, 3, 4], [1, 3, 5, 1, 3, 5, 1, 3]),
    )
    rad = {i: NS(l=n, Rt=lambda q, n=n: q**n * np.exp(-q * q)) for i, n in enumerate([0, 1, 2, 0, 1])}
    table = RadialFTTable(rad, qmax=10.0, nq=101)
    ref = TwoCenterOverlap(basis, st, table, 6.1, dstep=0.1)
    run = DeviceOverlap(basis, st, table, 6.1, dstep=0.1, device="cpu")
    assert ref.n_entries == run.n_entries
    for k in [[0.31, 0.2, -0.01], [0, 0, 0]]:
        got = run.device_sk(torch.tensor(k, dtype=torch.double), torch.complex128)
        np.testing.assert_allclose(got.numpy(), ref.Sk(k), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_padded_range_reader(tmp_path, dtype):
    w = Wavecar.__new__(Wavecar)
    w.nbands = 4
    w.nkpts = 2
    w.nplane = np.array([[6, 4], [6, 4]])
    w.cdtype = dtype
    w.recl = 10 * np.dtype(dtype).itemsize
    data = np.arange(220, dtype=dtype).reshape(22, 10)
    data += 1j * data
    data.tofile(tmp_path / "waves")
    with open(tmp_path / "waves", "rb") as w._f:
        np.testing.assert_array_equal(w.coeffs(1, 1), data[-4:, :4])
        np.testing.assert_array_equal(w.coeffs(0, 0, range(1, 4)), w.coeffs(0, 0, [1, 2, 3]))


@pytest.mark.parametrize("kind", ["cohp", "coop", "cobi"])
def test_grouped_pair_curves(kind):
    from gpucohp.analysis import Analysis, Pair, EnergyGrid

    g = np.random.default_rng(156)

    def z(shape):
        return g.normal(size=shape) + 1j * g.normal(size=shape)

    b = NS(nbasis=5, atom_slices=[slice(0, 1), slice(1, 3), slice(3, 5)])
    pairs = [
        Pair(i, a, c, (i, 0, -1), 1.4, False)
        for i, (a, c) in enumerate([(0, 1), (2, 1), (1, 0), (0, 2), (2, 1)])
    ]
    wav = NS(
        nspin=1,
        nkpts=3,
        efermi=0.0,
        kpoints=g.uniform(-0.5, 0.5, (3, 3)),
        eig=g.normal(size=(1, 3, 4)),
        occ=g.uniform(size=(1, 3, 4)),
    )
    results = [[dict(C1=z((5, 4)), C2=z((5, 4)), H2=z((5, 5)), S=z((5, 5))) for _ in range(3)]]
    eng = NS(Nb=4, device="cpu", wav=wav, kweights=[0.25, 0.5, 0.25], results=results)
    a = Analysis(eng, None, b, pairs, EnergyGrid(-3, 3, 80, 0.0), 0.25)
    batched = a.bonding(kind, 0, chunk=2)
    for p in pairs:
        p.orbitalwise = True
    ref = a.bonding(kind, 0, chunk=1)
    for key in ["atom", "atom_int", "at_ef"]:
        np.testing.assert_allclose(batched[key], ref[key], atol=2e-12, rtol=1e-12)


@pytest.mark.parametrize("failure", [True, False])
def test_batch_restores_directory(tmp_path, monkeypatch, failure):
    from pathlib import Path
    from gpucohp import cli

    paths = [tmp_path / "one", tmp_path / "two"]
    for p in paths:
        p.mkdir()
    before = Path.cwd()
    seen = []

    def fake(ap, args, log):
        seen.append(Path.cwd())
        log("icohp-only" if args.icohp_only else "full")
        if failure and len(seen) == 2:
            raise RuntimeError("bad input")

    monkeypatch.setattr(cli, "_run", fake)
    argv = [str(p) for p in paths] + ["--icohp-only"]
    if failure:
        with pytest.raises(RuntimeError, match="bad input"):
            cli.main(argv)
    else:
        cli.main(argv)
    assert Path.cwd() == before
    assert seen == paths
    assert all((p / "lobsterout").read_text().strip() == "icohp-only" for p in paths)
