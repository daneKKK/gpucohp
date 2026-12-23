"""Two-centre lattice sums assembled from array blocks on the compute device."""

import time
import numpy as np
import torch
from scipy.interpolate import CubicSpline
from .bessel import spherical_jn
from .sph import gaunt_real, real_ylm
from .twocenter import radial_product


def radial_splines(table, dmax, dstep, device):
    """One Bessel transform per angular order for all compatible shell pairs."""
    groups = {}
    for i, li in enumerate(table.l):
        for j in range(i, len(table.l)):
            lj = table.l[j]
            product = radial_product(table, i, j)
            for ell in range(abs(li - lj), li + lj + 1, 2):
                groups.setdefault(ell, {})[i, j] = product
    d = np.arange(0.0, dmax + 2 * dstep, dstep)
    grid = torch.as_tensor(d, device=device)
    cache = {}
    for ell, products in groups.items():
        nq = max(map(len, products.values()))
        q = torch.as_tensor(table.q[:nq], device=device)
        # Preserve the original pair-dependent q cutoff by zero padding.
        matrix = np.zeros((len(products), nq))
        for row, prod in zip(matrix, products.values()):
            row[: len(prod)] = prod
        values = torch.as_tensor(matrix, device=device)
        parts = [spherical_jn(ell, torch.outer(chunk, q)) @ values.T for chunk in grid.split(384)]
        p = CubicSpline(d, torch.cat(parts).cpu().numpy())
        coeff = torch.as_tensor(np.ascontiguousarray(p.c.transpose(2, 0, 1)), device=device)
        for key, poly, prod in zip(products, coeff, products.values()):
            cache[key, ell] = poly, prod.sum() if ell == 0 else 0.0
    return cache


def spline_values(p, distances, exact_zero, h):
    """Horner evaluation of a scipy CubicSpline on a uniform distance mesh."""
    index = (distances / h).long().clamp_max(p.shape[1] - 1)
    dx = distances - index * distances.new_tensor(h)
    a, b, c, d = p[:, index]
    return torch.where(distances < 1e-10, exact_zero, ((a * dx + b) * dx + c) * dx + d)


class DeviceOverlap:
    """Build real image blocks in batches and reduce whole atom pairs for S(k)."""

    def __init__(self, basis, structure, table, rmax_pair, *, device, log=None, dstep=0.02):
        self.nbasis = basis.nbasis
        self.groups = []
        self.device = torch.device(device)
        clock = time.perf_counter()
        ia, ib, translations, vectors, radii = structure.distance_arrays(rmax_pair)
        self.n_entries = len(radii)
        kinds = structure.species_of_atom
        labels = kinds[ia] * len(structure.symbols) + kinds[ib]
        starts = np.array([s.start for s in basis.atom_slices])
        gaunt = gaunt_real(lmax=int(table.l.max()))
        cache = radial_splines(table, rmax_pair, dstep, device)
        angular_tables = {}
        for label in np.unique(labels):
            indices = np.flatnonzero(labels == label)
            a, b = basis.atom_slices[ia[indices[0]]], basis.atom_slices[ib[indices[0]]]
            r1, r2 = basis.iradial[a], basis.iradial[b]
            n1, n2 = len(r1), len(r2)
            # Radial shells are contiguous blocks in VASP harmonic order.
            d = torch.as_tensor(radii[indices], device=device)
            v = torch.as_tensor(vectors[indices], device=device)
            blocks = v.new_zeros((len(d), n1, n2))
            harmonics = {}
            for i in np.unique(r1):
                for j in np.unique(r2):
                    l1, l2 = int(table.l[i]), int(table.l[j])
                    key = (min(i, j), max(i, j))
                    u0, w0 = np.flatnonzero(r1 == i)[0], np.flatnonzero(r2 == j)[0]
                    section = blocks[:, u0 : u0 + 2 * l1 + 1, w0 : w0 + 2 * l2 + 1]
                    for order in range(abs(l1 - l2), l1 + l2 + 1, 2):
                        if order not in harmonics:
                            harmonics[order] = real_ylm(order, v)
                        poly, zero = cache[key, order]
                        radial = spline_values(poly, d, zero, dstep)
                        idx = (l1, l2, order)
                        if idx not in angular_tables:
                            angular_tables[idx] = torch.as_tensor(gaunt[idx], device=device).flatten(0, 1).T
                        angular = harmonics[order] @ angular_tables[idx]
                        phase = ((1j) ** (l1 - l2 - order)).real
                        section.addcmul_(angular.reshape_as(section), radial[:, None, None], value=8 * phase)
            # Store only one small index per image, plus the AO indices per
            # distinct site pair. The image list is sorted by (ia,ib).
            keys = ia[indices] * structure.natoms + ib[indices]
            first = np.r_[0, np.flatnonzero(np.diff(keys)) + 1]
            pair = np.repeat(np.arange(len(first)), np.diff(np.r_[first, len(keys)]))
            rows = starts[ia[indices[first]]][:, None, None] + np.arange(n1)[None, :, None]
            cols = starts[ib[indices[first]]][:, None, None] + np.arange(n2)[None, None, :]
            self.groups.append(
                (
                    blocks.flatten(1),
                    torch.as_tensor(translations[indices], device=device, dtype=d.dtype),
                    torch.as_tensor(pair, device=device),
                    torch.as_tensor((rows * basis.nbasis + cols).reshape(len(first), -1), device=device),
                )
            )
        if log:
            log(f"  device overlap blocks constructed in {time.perf_counter() - clock:.2f} s")

    def device_sk(self, k, dtype):
        result = torch.empty(self.nbasis**2, dtype=dtype, device=self.device).zero_()
        for blocks, n, pair, flat in self.groups:
            angle = 2 * torch.pi * (n @ k.to(n.dtype))

            def reduce(weight):
                return blocks.new_zeros(flat.shape).index_add_(0, pair, blocks * weight[:, None])

            result[flat] = torch.complex(reduce(angle.cos()), reduce(angle.sin())).to(dtype)
        return result.reshape(self.nbasis, self.nbasis)
