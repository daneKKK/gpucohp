"""Expand collinear IBZ results in the AO basis, before either Fourier sum."""

from copy import copy
import xml.etree.ElementTree as ET
import numpy as np
from scipy.sparse import csr_matrix
from .sph import real_ylm, angular_grid


def operations(st, moments, tol):
    """One space-group element per point rotation. Keep magnetic sublattices."""
    try:
        import spglib
    except ImportError as exc:
        raise ImportError(
            "Space group expansion requires spglib (`pip install spglib`). "
            "Pass --no-symmetry only for full k-mesh calculations."
        ) from exc

    types = st.species_of_atom + 1
    if moments is not None:
        if len(moments) != st.natoms:
            raise ValueError("Expected exactly one collinear MAGMOM per site")
        _, types = np.unique(np.c_[types, moments], axis=0, return_inverse=True)
        types = types.reshape(-1) + 1
    sym = spglib.get_symmetry((st.lattice, st.frac, types), symprec=tol)
    if sym is None:
        raise ValueError("spglib could not determine crystal symmetries")
    seen = set()
    yield np.eye(3, dtype=int), np.arange(st.natoms), np.zeros_like(st.frac, dtype=int)
    seen.add(tuple(np.eye(3, dtype=int).flat))
    for rot, trans in zip(sym["rotations"], sym["translations"]):
        key = tuple(rot.flat)
        if key in seen:
            continue
        seen.add(key)
        # R tau_i + t = tau_perm[i] + L_i. L_j-L_i enters pair phases.
        delta = (st.frac @ rot.T + trans)[:, None, :] - st.frac[None, :, :]
        match = np.linalg.norm((delta - delta.round()) @ st.lattice, axis=2) <= tol * 2
        match &= types[:, None] == types[None, :]
        if not (np.all(match.sum(0) == 1) and np.all(match.sum(1) == 1)):
            raise ValueError("Ambiguous symmetry mapping of sites")
        perm = match.argmax(1)
        shift = np.rint(delta[np.arange(st.natoms), perm]).astype(int)
        yield rot, perm, shift


def orbital_rotation(ell, cart_rot):
    """Real Y_l representation, including parity under improper rotations."""
    v, w = angular_grid(8, 16)
    a = (real_ylm(ell, v @ cart_rot.T).T * w) @ real_ylm(ell, v)
    u, _, vh = np.linalg.svd(a)
    return u @ vh


def ao_transform(st, basis, op, k):
    rot, perm, shift = op
    r = st.lattice.T @ rot @ np.linalg.inv(st.lattice.T)
    shells = {ell: orbital_rotation(ell, r) for ell in set(basis.l)}
    rows, cols, vals = [], [], []
    phases = np.exp(-2j * np.pi * (shift @ k))
    for i, j in enumerate(perm):
        a, b = basis.atom_slices[i], basis.atom_slices[j]
        p, q = a.start, b.start
        while p < a.stop:
            block = shells[basis.l[p]]
            n = len(block)
            ii, jj = np.indices((n, n))
            rows.extend((q + ii).ravel())
            cols.extend((p + jj).ravel())
            vals.extend((phases[i] * block).ravel())
            p += n
            q += n
    return csr_matrix((vals, (rows, cols)), shape=(basis.nbasis, basis.nbasis))


def stars(points, weights, mesh, ops):
    """Map each full grid point exactly once. Reject incompatible reductions."""
    mesh = np.asarray(mesh, dtype=int)
    if mesh.shape != (3,) or np.any(mesh < 1):
        raise ValueError("A regular 3D k mesh is required")
    offset = points[0] * mesh
    full = int(np.prod(mesh))
    used = set()
    inv = [np.rint(np.linalg.inv(op[0])).astype(int) for op in ops]
    for ik, k in enumerate(points):
        star = {}
        for conjugate in (False, True):
            for j, m in enumerate(inv):
                x = (-k if conjugate else k) @ m
                z = x * mesh - offset
                if np.max(np.abs(z - np.rint(z))) > 1e-5:
                    continue
                key = tuple(np.rint(z).astype(int) % mesh)
                star.setdefault(key, (ik, j, x - np.rint(x), conjugate))
        if used.intersection(star) or abs(weights[ik] - len(star) / full) > 1e-7:
            raise ValueError(f"IBZ star/weight mismatch at k point {ik + 1}. Check mesh, MAGMOM and SYMPREC")
        used.update(star)
        yield from star.values()
    if len(used) != full:
        raise ValueError("IBZ stars do not cover the complete k mesh")


def expand(engine, mesh, ops):
    """An analysis-only view. Leave the input WAVECAR and projections intact."""
    wav = engine.wav
    star = list(stars(wav.kpoints, engine.kweights, mesh, ops))
    indices = np.array([s[0] for s in star])
    view = copy(engine)
    w = view.wav = copy(wav)
    view.ibz_parent = indices
    view.ibz_eig = wav.eig
    w.nkpts = len(star)
    w.kpoints = np.array([s[2] for s in star])
    w.eig, w.occ = wav.eig[:, indices], wav.occ[:, indices]
    view.kweights = np.full(w.nkpts, 1.0 / w.nkpts)
    view.results = [[] for _ in range(w.nspin)]
    for ik, j, k, conj in star:
        u = ao_transform(engine.st, engine.basis, ops[j], k) if j else None
        for spin in range(w.nspin):
            d = engine.results[spin][ik].copy()
            for key in ("C1", "C2", "Cn", "H2", "S"):
                if key not in d:
                    continue
                x = d[key].conj() if conj else d[key]
                if u is not None:
                    x = u @ x
                    if key in ("H2", "S"):
                        x = (u @ x.conj().T).conj().T
                d[key] = x
            if conj and "Oorth" in d:
                d["Oorth"] = d["Oorth"].conj()
            view.results[spin].append(d)
    return view


def expand_vasp(engine, path="vasprun.xml", tol=None, automatic=False):
    # Only read the header of vasprun.xml, not the large eigenvector datasets.
    root = None
    for event, node in ET.iterparse(path, events=("start", "end")):
        if root is None:
            root = node
        if event == "end" and node.tag == "parameters":
            break

    def param(key, default):
        return root.findtext(f"./parameters//*[@name='{key}']", default).strip()

    mesh = np.fromstring(root.findtext("./kpoints/generation/v[@name='divisions']", ""), int, sep=" ")
    if mesh.size != 3:
        if automatic:
            return engine
        raise ValueError("Expected automatic k mesh divisions in vasprun.xml")
    if np.prod(mesh) == engine.wav.nkpts and np.allclose(engine.kweights, 1 / engine.wav.nkpts):
        return engine
    if any(param(k, "F").upper().strip(".").startswith("T") for k in ("LSORBIT", "LNONCOLLINEAR")):
        raise ValueError("Symmetry expansion requires collinear spin without SOC")
    if int(param("ISYM", "2")) == 0:
        # VASP still folds k and -k for ISYM=0. No spatial rotations needed.
        return expand(engine, mesh, [(np.eye(3), None, None)])
    moments = None
    if engine.wav.nspin == 2:
        raw = param("MAGMOM", "")
        moments = np.fromstring(raw, sep=" ") if raw else None
    tol = tol or float(param("SYMPREC", "1e-5"))
    ops = list(operations(engine.st, moments, tol))
    return expand(engine, mesh, ops)
