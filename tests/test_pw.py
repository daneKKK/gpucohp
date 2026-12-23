"""Check the packed Fourier table against direct per-orbital evaluation."""

import math
import pytest
import torch
from gpucohp.engine import ProjectionEngine
from gpucohp.sph import real_ylm


@pytest.mark.parametrize("rd,cd", [(torch.float64, torch.complex128), (torch.float32, torch.complex64)])
@pytest.mark.parametrize("which", ["proj", "basis"])
def test_packed_phases(rd, cd, which):
    eng = ProjectionEngine.__new__(ProjectionEngine)
    eng.cdtype, eng.rdtype, eng.device = cd, rd, torch.device("cpu")
    eng.omega, eng.lmax = 17.0, 3
    gen = torch.Generator().manual_seed(433)
    q = torch.randn((111, 3), dtype=rd, generator=gen)
    q[0] = 0.0
    eng.tau = torch.randn((3, 3), dtype=rd, generator=gen)
    eng.qtab = torch.linspace(0.0, 10.0, 101, dtype=rd)
    table = torch.randn((4, len(eng.qtab)), dtype=rd, generator=gen)
    lm = [(ell, m) for ell in (3, 0, 2, 1, 2) for m in range(2 * ell + 1)]
    rows = torch.tensor([pair[0] for pair in lm])
    sites = torch.arange(len(rows)) % 3
    indices = eng._angular_indices(*zip(*lm))
    if which == "basis":
        eng.bas_ylm, eng.bas_il = indices
        eng.bas_rad, eng.bas_atom, eng.Rt_tab = rows, sites, table
        pref = 4 * math.pi
    else:
        eng.proj_ylm, eng.proj_il = indices
        eng.proj_type, eng.proj_atom, eng.pq_tab = rows, sites, table
        pref = 1.0
    radial = eng._interp(table, torch.linalg.norm(q, dim=1))
    expected = torch.stack(
        [
            (-1j) ** ell * real_ylm(ell, q)[:, m] * radial[ell] * torch.exp(-1j * (q @ eng.tau[site]))
            for (ell, m), site in zip(lm, sites)
        ]
    ) * (pref / math.sqrt(eng.omega))
    torch.testing.assert_close(eng._atom_centered_pw(q, which), expected)
