"""Create a fixed-charge VASP continuation without touching the SCF directory."""

import argparse
import re
import shutil
from pathlib import Path


def tags(text):
    # VASP permits semicolon-separated assignments and ! / # comments.
    if "\\" in text or '"""' in text:
        raise ValueError("Please expand multiline INCAR settings before using the restart helper")
    result = {}
    for line in text.splitlines():
        for item in re.split("[!#]", line, 1)[0].split(";"):
            if "=" in item:
                key, val = item.split("=", 1)
                result[key.strip().upper()] = val.strip()
    return result


def prepare(source, target, bands, steps=10, lmax=4):
    """Require a converged static SCF and keep the same cell, spin and k mesh."""
    source, target = Path(source), Path(target)
    params = tags((source / "INCAR").read_text())
    out = (source / "OUTCAR").read_text(errors="replace")
    if (
        "aborting loop because EDIFF is reached" not in out
        or int(params.get("NSW", 0))
        or int(params.get("ICHARG", 2)) >= 10
    ):
        raise ValueError("A converged static SCF is required")
    if int(params.get("LMAXMIX", 2)) < lmax:
        raise ValueError(f"Set LMAXMIX >= {lmax} already in the source SCF")
    if bands < 1 or steps < 1:
        raise ValueError("bands and steps must be positive")
    previous = re.search(r"\bNBANDS=\s*(\d+)", out)
    if previous and bands < int(previous[1]):
        raise ValueError("The continuation would discard SCF bands")
    files = ["INCAR", "POSCAR", "POTCAR", "CHGCAR", "WAVECAR"]
    for opt in ("KPOINTS", "lobsterin"):
        if (source / opt).is_file():
            files.append(opt)
    for name in files:
        if not (source / name).stat().st_size:
            raise ValueError(f"Empty {name} in SCF directory")
    params.update(
        ICHARG=11,
        ISTART=1,
        NBANDS=bands,
        ALGO="Normal",
        NELM=steps,
        EDIFF=0,
        LCHARG=".FALSE.",
        LWAVE=".TRUE.",
    )
    for k in ("IALGO", "NELMDL", "NELMIN", "LVTOT", "LVHAR", "LWAP", "ELPH_PREPARE"):
        params.pop(k, None)
    target.mkdir(parents=True, exist_ok=False)
    for name in files[1:]:
        shutil.copyfile(source / name, target / name)
    (target / "INCAR").write_text("".join(f"{k} = {v}\n" for k, v in params.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scf")
    parser.add_argument("target")
    parser.add_argument("--bands", required=True, type=int)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--lmax", type=int, default=4)
    args = parser.parse_args()
    prepare(args.scf, args.target, args.bands, args.steps, args.lmax)
    print(
        f"Prepared {args.target} for {args.steps} fixed-density iterations. "
        "Check the WAVECAR restart and convergence of the empty states against a longer run."
    )


if __name__ == "__main__":
    main()
