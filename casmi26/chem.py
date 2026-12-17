"""Basic mass, adduct, fingerprint, and tautomer canonicalization helpers."""

from __future__ import annotations

import hashlib
import re

import numpy as np

PROTON = 1.007276466812
ELECTRON = 0.000548579909
MONO = {
    "H": 1.00782503207,
    "C": 12.0,
    "N": 14.0030740048,
    "O": 15.99491461956,
    "P": 30.97376163,
    "S": 31.97207100,
    "F": 18.99840322,
    "Cl": 34.96885268,
    "Br": 78.9183371,
    "I": 126.904473,
    "Na": 22.9897692809,
    "K": 38.96370668,
    "Si": 27.9769265325,
    "B": 11.0093054,
    "Se": 79.9165213,
    "Li": 7.01600455,
    "As": 74.9215965,
    "Fe": 55.9349375,
    "Ca": 39.96259098,
    "Mg": 23.9850417,
}
FP_BITS = 2048
FP_RADIUS = 3
_FORMULA = re.compile(r"([A-Z][a-z]?)(\d*)")
_ADDUCT = re.compile(r"^\[(\d*)M(.*)\](\d*)([+-])$")
_GROUP = re.compile(r"([+-])(\d*)([A-Za-z0-9]+)")
_gen = None


def parse_formula(formula: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for el, n in _FORMULA.findall(formula or ""):
        if el:
            counts[el] = counts.get(el, 0) + (int(n) if n else 1)
    return counts


def formula_mass(formula: str) -> float:
    return sum(MONO[el] * n for el, n in parse_formula(formula).items())


def parse_adduct(adduct: str) -> tuple[int, float, int] | None:
    m = _ADDUCT.match(adduct.replace(" ", ""))
    if m is None:
        return None
    nmol = int(m.group(1) or 1)
    charge = int(m.group(3) or 1) * (1 if m.group(4) == "+" else -1)
    delta = 0.0
    for sign, mult, group in _GROUP.findall(m.group(2)):
        try:
            mass = formula_mass(group)
        except KeyError:
            return None
        delta += (1 if sign == "+" else -1) * int(mult or 1) * mass
    return nmol, delta, charge


def neutral_mass(precursor_mz: float, adduct: str) -> float:
    p = parse_adduct(adduct)
    if p is None:
        return float("nan")
    nmol, delta, charge = p
    return (precursor_mz * abs(charge) - delta + charge * ELECTRON) / nmol


def _generator():
    global _gen
    if _gen is None:
        from rdkit.Chem import rdFingerprintGenerator

        _gen = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)
    return _gen


def morgan_fp(smiles: str) -> np.ndarray:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    out = np.zeros(FP_BITS, np.uint8)
    if mol is None:
        return out
    np.minimum(_generator().GetCountFingerprintAsNumPy(mol), 255, out=out, casting="unsafe")
    return out


def canonicalize_tautomer(smiles: str) -> str | None:
    """Rewrite a SMILES string into a canonical tautomer and strip stereochemistry."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    enumerator = rdMolStandardize.TautomerEnumerator()
    mol = enumerator.Canonicalize(mol)
    return Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)


def key_hash(keys: list[str]) -> np.ndarray:
    return np.array(
        [int.from_bytes(hashlib.blake2b(k.encode(), digest_size=8).digest(), "little", signed=True) for k in keys],
        dtype=np.int64,
    )
