"""Structure identity, cleaning and adduct masses.

Every structure in this project is identified by its ``match_key``: the first
14 characters of the InChIKey after RDKit tautomer canonicalisation. This is
how the competition scorer compares answers, so labels, splits, candidate
deduplication and submissions all use the same key.

RDKit is imported lazily so that the mass utilities work without it.
"""
from __future__ import annotations

import re

# Monoisotopic masses (Da)
PROTON = 1.007276467
ELECTRON = 0.000548580
H2O = 18.010564684

# m/z = neutral mass + shift, for the ten adducts used in the test set.
# Proton and electron masses are both accounted for; ignoring the electron
# shifts results by about 1.5 ppm.
ADDUCT_SHIFT = {
    "[M+H]+": PROTON,
    "[M+NH4]+": 18.034374128 - ELECTRON,
    "[M-H2O+H]+": PROTON - H2O,
    "[M-2H2O+H]+": PROTON - 2 * H2O,
    "[M+Na]+": 22.989769282 - ELECTRON,
    "[M+K]+": 38.963706486 - ELECTRON,
    "[M-H]-": -PROTON,
    "[M-H2O-H]-": -PROTON - H2O,
    "[M+CH2O2-H]-": 46.005479304 - PROTON,
    "[M+Cl]-": 34.968852682 + ELECTRON,
}

# Alternative spellings found in public libraries, mapped to the test names.
ADDUCT_ALIAS = {a: a for a in ADDUCT_SHIFT}
ADDUCT_ALIAS.update({
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOOH-H]-": "[M+CH2O2-H]-",
    "[M-H-H2O]-": "[M-H2O-H]-",
})

ISOTOPE_LABEL = re.compile(r"\[\d+[A-Z]")


def neutral_mass(precursor_mz: float, adduct: str) -> float:
    """Neutral monoisotopic mass implied by a precursor m/z and its adduct."""
    return precursor_mz - ADDUCT_SHIFT[ADDUCT_ALIAS[adduct]]


def ppm_error(observed: float, theoretical: float) -> float:
    """Signed mass error in parts per million."""
    return (observed - theoretical) / theoretical * 1e6


def mass_window(mass: float, ppm: float = 10.0) -> tuple[float, float]:
    """Lower and upper neutral mass bounds for candidate retrieval."""
    delta = mass * ppm * 1e-6
    return mass - delta, mass + delta


def has_isotope_label(smiles: str) -> bool:
    """True for SMILES with explicit isotope labels such as [2H] or [13C]."""
    return bool(ISOTOPE_LABEL.search(smiles))


def match_key(smiles: str) -> str | None:
    """Scorer-compatible structure key, or None if RDKit cannot parse it."""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    return Chem.MolToInchiKey(mol)[:14]


def clean_and_key(smiles: str):
    """Clean an external structure and return (smiles, mono_mass, match_key).

    Keeps the largest fragment (drops counter-ions), neutralises charges,
    rejects structures that stay charged, and removes stereochemistry.
    Returns None when any step fails. Used for COCONUT and other databases.
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        if "." in smiles:
            mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
        mol = rdMolStandardize.Uncharger().uncharge(mol)
        if Chem.GetFormalCharge(mol) != 0:
            return None
        Chem.RemoveStereochemistry(mol)
        smi = Chem.MolToSmiles(mol)
        canon = rdMolStandardize.TautomerEnumerator().Canonicalize(Chem.MolFromSmiles(smi))
        return smi, Descriptors.ExactMolWt(mol), Chem.MolToInchiKey(canon)[:14]
    except Exception:
        return None
