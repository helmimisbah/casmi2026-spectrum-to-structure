import pytest

from casmi.chem import ADDUCT_ALIAS, ADDUCT_SHIFT, has_isotope_label, mass_window, neutral_mass, ppm_error

GLUCOSE_MASS = 180.063388  # C6H12O6, monoisotopic


def test_ten_test_adducts():
    assert len(ADDUCT_SHIFT) == 10
    assert all(ADDUCT_ALIAS[a] == a for a in ADDUCT_SHIFT)


def test_glucose_protonated_round_trip():
    mz = GLUCOSE_MASS + ADDUCT_SHIFT["[M+H]+"]
    assert mz == pytest.approx(181.070664, abs=1e-5)
    assert abs(ppm_error(neutral_mass(mz, "[M+H]+"), GLUCOSE_MASS)) < 0.01


def test_alias_spelling():
    mz = GLUCOSE_MASS + ADDUCT_SHIFT["[M-H2O+H]+"]
    assert neutral_mass(mz, "[M+H-H2O]+") == pytest.approx(GLUCOSE_MASS)


def test_negative_mode_shifts():
    assert ADDUCT_SHIFT["[M-H]-"] < 0
    assert ADDUCT_SHIFT["[M+Cl]-"] == pytest.approx(34.969401, abs=1e-6)


def test_mass_window_is_10_ppm():
    lo, hi = mass_window(400.0, 10.0)
    assert hi - lo == pytest.approx(0.008)


def test_isotope_label_regex():
    assert has_isotope_label("[2H]C(=O)O")
    assert has_isotope_label("O=[13C]O")
    assert not has_isotope_label("[NH4+]")
    assert not has_isotope_label("CCO")


def test_match_key_matches_official_glucose_example():
    pytest.importorskip("rdkit")
    from casmi.chem import match_key

    assert match_key("OCC1OC(O)C(O)C(O)C1O") == "WQZGKKKJIJFFOK"


def test_clean_and_key_strips_salt_and_stereo():
    pytest.importorskip("rdkit")
    from casmi.chem import clean_and_key

    plain = clean_and_key("CC(N)C(=O)O")
    salt = clean_and_key("C[C@H](N)C(=O)O.Cl")
    assert plain is not None and salt is not None
    assert salt[2] == plain[2]
    assert salt[1] == pytest.approx(89.047678, abs=1e-5)
