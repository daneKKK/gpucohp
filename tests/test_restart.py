"""Tests for the fixed-density VASP continuation helper (gpucohp-restart)."""

import pytest
from gpucohp.restart import prepare, tags


def _make_scf(path, incar="ISYM=0; LMAXMIX=4 ! d element\nISPIN=2\n", outcar="NBANDS= 32\naborting loop because EDIFF is reached\n"):
    path.mkdir(parents=True, exist_ok=True)
    for f in ("POSCAR", "POTCAR", "WAVECAR", "CHGCAR"):
        (path / f).write_text("original")
    (path / "INCAR").write_text(incar)
    (path / "OUTCAR").write_text(outcar)


def test_tags_parser_handles_semicolons_and_comments():
    parsed = tags("ISYM = 2 ; LMAXMIX = 4 ! inline\n# full comment\nLWAP = .TRUE. # hash\n")
    assert parsed == {"ISYM": "2", "LMAXMIX": "4", "LWAP": ".TRUE."}
    with pytest.raises(ValueError, match="multiline"):
        tags("MAGMOM = 1 \\\n 1\n")


def test_fixed_charge_restart_prepares_isolated_copy(tmp_path):
    scf = tmp_path / "scf"
    _make_scf(scf, incar="ISYM=0; LMAXMIX=2 ! default\n")
    target = tmp_path / "nscf"
    with pytest.raises(ValueError, match="LMAXMIX"):
        prepare(scf, target, 42)

    (scf / "INCAR").write_text("ISYM=0; LMAXMIX=4; IALGO=48; LVTOT=.TRUE.; ISPIN=2\n")
    (scf / "KPOINTS").write_text("Gamma\n")
    (scf / "lobsterin").write_text("cohpGenerator from 1.0 to 3.0\n")
    prepare(scf, target, 42, steps=5)

    p = tags((target / "INCAR").read_text())
    assert [p[k] for k in ("ISYM", "ISPIN", "ISTART", "ICHARG", "NBANDS", "NELM", "LCHARG", "LWAVE")] == [
        "0", "2", "1", "11", "42", "5", ".FALSE.", ".TRUE.",
    ]
    assert "IALGO" not in p and "LVTOT" not in p
    assert (target / "KPOINTS").is_file() and (target / "lobsterin").is_file()

    (target / "WAVECAR").write_text("different")
    assert (scf / "WAVECAR").read_text() == "original"

    with pytest.raises(FileExistsError):
        prepare(scf, target, 42)


def test_restart_validation_guards(tmp_path):
    scf = tmp_path / "scf"
    _make_scf(scf, outcar="still running")
    with pytest.raises(ValueError, match="converged static SCF"):
        prepare(scf, tmp_path / "t1", 42)

    _make_scf(scf, incar="NSW=10\nLMAXMIX=4\n")
    with pytest.raises(ValueError, match="converged static SCF"):
        prepare(scf, tmp_path / "t2", 42)

    _make_scf(scf, incar="LMAXMIX=4\n", outcar="NBANDS= 64\naborting loop because EDIFF is reached\n")
    with pytest.raises(ValueError, match="discard SCF bands"):
        prepare(scf, tmp_path / "t3", 42)

    (scf / "CHGCAR").write_text("")
    with pytest.raises(ValueError, match="Empty CHGCAR"):
        prepare(scf, tmp_path / "t4", 80)
