# Changelog

All notable changes to `gpucohp` are documented in this file.

## [0.2.0] - 2026-12-23

### Added
- **Automatic reduced k-mesh symmetry expansion (`ISYM = 0` and collinear `ISYM = 2`)**:
  expands projected atomic-orbital matrices from the irreducible Brillouin zone
  (`vasprun.xml` + `spglib`) without unfolding `WAVECAR`. Handles time-reversal
  folding (`ISYM = 0`), collinear magnetic space groups (`ISYM = 2` with `MAGMOM`),
  and tetrahedron integration (`ISMEAR = -5`). Controlled via `--symmetry` /
  `--no-symmetry` and `--symprec`.
- **`--icohp-only` fast path**: computes and writes `ICOHPLIST.lobster` directly
  from occupied density matrices and real-space Hamiltonians without evaluating
  full energy grids or secondary output files.
- **Sequential multi-directory batch CLI**: `gpucohp dir1 dir2 ...` processes
  multiple VASP run directories in one Python/CUDA process, restoring the working
  directory and closing file handles cleanly between runs.
- **`gpucohp-restart` helper**: prepares an isolated fixed-charge VASP
  continuation (`ICHARG = 11`, `ISTART = 1`, `NELM`) to raise `NBANDS` from a
  converged static SCF without modifying the source directory.
- **GPU two-center overlap assembly (`DeviceOverlap`)**: builds overlap lattice
  sums directly on CUDA devices and accelerates pair-curve contraction via
  batched matrix multiplication (`_atom_curves`).
- **`--version` CLI option**.

### Performance & Fixes
- Packed atomic plane-wave phases per site across angular channels (`engine.py`).
- Single-read contiguous band-block loader and explicit `close()` for `WAVECAR`.
- Bounded numeric block parsing in `POTCAR` and cached on-site PAW augmentation
  blocks per species.
- Terminating Horner series for STO radial Fourier transforms (`sto.py`).
- Fixed high-order spherical harmonic pole precision (`sph.py`) and added native
  torch `real_ylm` support for `l > 3`.
- Faster tabular formatting for `COHPCAR`/`COOPCAR`/`COBICAR` outputs.
- Added `spglib>=2` to core dependencies so automatic `ISYM = 2` expansion works
  out of the box.

## [0.1.1] - 2026-09-27

- Initial Zenodo release with full-mesh GPU projection, Koga/Bunge basis sets,
  `gpucohp-basis import`, tetrahedron integration, and LOBSTER 5.1.1 benchmarks.
