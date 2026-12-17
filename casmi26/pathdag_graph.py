"""Molecular graph features, 8-dim bond-physics descriptors, and fragmentation DAG enumeration."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

UPPER_MZ = 1500.0
NBINS = 150000
BIN_SCALE = (NBINS - 1) / UPPER_MZ

H_MASS = 1.007825032
E_MASS = 0.000548580
PROTON_MASS = H_MASS - E_MASS

ION_MASS_MAP: dict[str, float] = {
    "[M+H]+": 1.00727647,
    "[M+Na]+": 22.989218,
    "[M-H]-": -1.00727647,
}

ELEMENTS = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se")
EL_TO_IDX = {s: i for i, s in enumerate(ELEMENTS)}
ELEM_MASS = (
    12.0,
    14.003074005,
    15.994914620,
    31.972071174,
    30.973761998,
    18.998403163,
    34.968852682,
    78.9183376,
    126.904473,
    11.0093054,
    27.9769265,
    79.9165218,
    0.0,
)
ELEM_MASS_BY_SYM = {s: m for s, m in zip(ELEMENTS, ELEM_MASS)}

PAULING_EN: dict[str, float] = {
    "C": 2.55, "N": 3.04, "O": 3.44, "S": 2.58, "P": 2.19,
    "F": 3.98, "Cl": 3.16, "Br": 2.96, "I": 2.66, "B": 2.04, "Si": 1.90, "Se": 2.55,
}
HALOGENS = {"F", "Cl", "Br", "I"}

MAX_ATOMS = 100
DAG_CAP_SMALL = 512
DAG_CAP_LARGE = 1024
DAG_HA_THRESH = 35

ATOM_VOCAB = (14, 2, 8, 8, 6, 2, 16, 8)
BOND_VOCAB_V1 = (6, 2, 2)
BOND_VOCAB_V2 = (6, 2, 2, 16, 2, 8, 8, 6)
NSHIFT = 13
SHIFTS = tuple(range(-6, 7))

_C_M, _H_M, _N_M, _O_M, _S_M, _P_M = (
    12.0, 1.007825032, 14.003074005, 15.994914620, 31.972071174, 30.973761998
)

REARR_CHANNELS: list[tuple[str, bool, int, int, int, int, int, int]] = [
    ("-H2O", True, 0, 2, 0, 1, 0, 0),
    ("-2H2O", True, 0, 4, 0, 2, 0, 0),
    ("-CO", True, 1, 0, 0, 1, 0, 0),
    ("-CO2", True, 1, 0, 0, 2, 0, 0),
    ("-NH3", True, 0, 3, 1, 0, 0, 0),
    ("-CH2O", True, 1, 2, 0, 1, 0, 0),
    ("-C2H2O", True, 2, 2, 0, 1, 0, 0),
    ("-C2H4", True, 2, 4, 0, 0, 0, 0),
    ("-CH3OH", True, 1, 4, 0, 1, 0, 0),
    ("-HCOOH", True, 1, 2, 0, 2, 0, 0),
    ("-C3H6", True, 3, 6, 0, 0, 0, 0),
    ("-SO3", True, 0, 0, 0, 3, 1, 0),
    ("-HPO3", True, 0, 1, 0, 3, 0, 1),
    ("-C5H8O4", True, 5, 8, 0, 4, 0, 0),
    ("-C6H10O5", True, 6, 10, 0, 5, 0, 0),
    ("-C6H8O6", True, 6, 8, 0, 6, 0, 0),
    ("-C7H6O5", True, 7, 6, 0, 5, 0, 0),
    ("-3H2O", True, 0, 6, 0, 3, 0, 0),
    ("-H2O-NH3", True, 0, 5, 1, 1, 0, 0),
    ("-H2O-CO2", True, 1, 2, 0, 3, 0, 0),
    ("-2CO", True, 2, 0, 0, 2, 0, 0),
    ("-CO-CO2", True, 2, 0, 0, 3, 0, 0),
    ("-H2O-CH3OH", True, 1, 6, 0, 2, 0, 0),
    ("-H2O-C2H2O", True, 2, 4, 0, 2, 0, 0),
    ("-H2O-C2H4", True, 2, 6, 0, 1, 0, 0),
    ("-NH3-CO", True, 1, 3, 1, 1, 0, 0),
    ("-NH3-CO2", True, 1, 3, 1, 2, 0, 0),
    ("-CH2O-H2O", True, 1, 4, 0, 2, 0, 0),
    ("-C2H2O-CO", True, 3, 2, 0, 2, 0, 0),
    ("-C6H10O5-H2O", True, 6, 12, 0, 6, 0, 0),
    ("-C6H10O4", True, 6, 10, 0, 4, 0, 0),
    ("-H3PO4", True, 0, 3, 0, 4, 0, 1),
    ("C4H9+", False, 4, 9, 0, 0, 0, 0),
    ("C5H9+", False, 5, 9, 0, 0, 0, 0),
    ("C5H11+", False, 5, 11, 0, 0, 0, 0),
    ("C6H5+", False, 6, 5, 0, 0, 0, 0),
    ("C6H7+", False, 6, 7, 0, 0, 0, 0),
    ("C7H7+", False, 7, 7, 0, 0, 0, 0),
    ("C7H5O+", False, 7, 5, 0, 1, 0, 0),
    ("C8H9+", False, 8, 9, 0, 0, 0, 0),
    ("C7H7O+", False, 7, 7, 0, 1, 0, 0),
    ("C7H5O2+", False, 7, 5, 0, 2, 0, 0),
    ("C5H6N5+", False, 5, 6, 5, 0, 0, 0),
    ("C5H15NO4P+", False, 5, 15, 1, 4, 0, 1),
    ("C6H9O4+", False, 6, 9, 0, 4, 0, 0),
    ("C6H11O5+", False, 6, 11, 0, 5, 0, 0),
    ("C4H6N+", False, 4, 6, 1, 0, 0, 0),
    ("C4H8N+", False, 4, 8, 1, 0, 0, 0),
]
N_REARR = len(REARR_CHANNELS)


def _rdkit_maps():
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    ht = Chem.HybridizationType
    bt = Chem.BondType
    hyb_map = {ht.SP: 1, ht.SP2: 2, ht.SP3: 3, ht.SP3D: 4, ht.SP3D2: 5}
    bond_type_map = {bt.SINGLE: 1, bt.DOUBLE: 2, bt.TRIPLE: 3, bt.AROMATIC: 4}
    bond_score_base = {bt.SINGLE: 1.0, bt.AROMATIC: 3.0, bt.DOUBLE: 2.0, bt.TRIPLE: 3.5}
    return Chem, bt, hyb_map, bond_type_map, bond_score_base


def _has_double_o_or_s(atom, bt) -> bool:
    return any(nb.GetBondType() == bt.DOUBLE and nb.GetOtherAtom(atom).GetSymbol() in ("O", "S") for nb in atom.GetBonds())


def _has_double_o(atom, bt) -> bool:
    return any(nb.GetBondType() == bt.DOUBLE and nb.GetOtherAtom(atom).GetSymbol() == "O" for nb in atom.GetBonds())


def _is_pi_adjacent(atom, exclude_idx: int, bt) -> bool:
    if atom.GetIsAromatic():
        return True
    for nb in atom.GetBonds():
        if nb.GetOtherAtom(atom).GetIdx() != exclude_idx and nb.GetBondType() in (bt.DOUBLE, bt.TRIPLE, bt.AROMATIC):
            return True
    return False


def _count_hetero_neighbors(atom) -> int:
    return sum(1 for na in atom.GetNeighbors() if na.GetSymbol() in ("O", "N", "S"))


def compute_bond_physics_8d(mol) -> np.ndarray:
    """Compute 8-dim categorical bond features (E, 8) uint8 for a canonical RDKit molecule."""
    _, bt, _, bond_type_map, _ = _rdkit_maps()
    bl = list(mol.GetBonds())
    if not bl:
        return np.zeros((0, 8), dtype=np.uint8)
    ri = mol.GetRingInfo()
    out = np.zeros((len(bl), 8), dtype=np.uint8)

    for idx, b in enumerate(bl):
        u, v = b.GetBeginAtom(), b.GetEndAtom()
        su, sv = u.GetSymbol(), v.GetSymbol()
        b_type = b.GetBondType()
        btype = bond_type_map.get(b_type, 1)
        is_conj = 1 if b.GetIsConjugated() else 0
        in_ring = 1 if b.IsInRing() else 0
        min_ring = min(ri.MinBondRingSize(b.GetIdx()), 15) if in_ring else 0
        is_amide = b_type == bt.SINGLE and (
            (su == "C" and sv == "N" and _has_double_o_or_s(u, bt))
            or (sv == "C" and su == "N" and _has_double_o_or_s(v, bt))
        )
        is_rot = int(b_type == bt.SINGLE and not in_ring and not is_conj and not is_amide and u.GetDegree() > 1 and v.GetDegree() > 1)

        pair = {su, sv}
        if su == "C" and sv == "C":
            pol = 0
        elif pair == {"C", "N"}:
            pol = 1
        elif pair == {"C", "O"}:
            pol = 2
        elif (su == "C" and sv in ("S", "P")) or (sv == "C" and su in ("S", "P")):
            pol = 3
        elif (su == "C" and sv in HALOGENS) or (sv == "C" and su in HALOGENS):
            pol = 4
        elif su in ("N", "O") and sv in ("N", "O"):
            pol = 5
        elif (su in ("S", "P") and sv in ("O", "N")) or (sv in ("S", "P") and su in ("O", "N")):
            pol = 6
        else:
            pol = 7

        motif = 0
        if b_type == bt.SINGLE and (
            (su in ("S", "P") and sv in ("O", "N") and _has_double_o(u, bt))
            or (sv in ("S", "P") and su in ("O", "N") and _has_double_o(v, bt))
        ):
            motif = 6
        elif is_amide:
            motif = 1
        elif b_type == bt.SINGLE and (
            (su == "C" and sv == "O" and _has_double_o(u, bt))
            or (sv == "C" and su == "O" and _has_double_o(v, bt))
        ):
            motif = 2
        elif b_type == bt.SINGLE and (
            (su == "C" and sv in ("O", "N") and _count_hetero_neighbors(u) >= 2)
            or (sv == "C" and su in ("O", "N") and _count_hetero_neighbors(v) >= 2)
        ):
            motif = 3
        elif b_type == bt.SINGLE and not in_ring and (
            (su == "C" and _is_pi_adjacent(u, v.GetIdx(), bt))
            or (sv == "C" and _is_pi_adjacent(v, u.GetIdx(), bt))
            or (
                su == "C"
                and sv == "C"
                and (
                    any(_is_pi_adjacent(na, u.GetIdx(), bt) for na in u.GetNeighbors() if na.GetIdx() != v.GetIdx())
                    or any(_is_pi_adjacent(na, v.GetIdx(), bt) for na in v.GetNeighbors() if na.GetIdx() != u.GetIdx())
                )
            )
        ):
            motif = 5
        elif b_type == bt.SINGLE and ((su == "C" and sv in ("O", "S")) or (sv == "C" and su in ("O", "S"))):
            motif = 4
        elif b_type in (bt.DOUBLE, bt.TRIPLE) and (su != "C" or sv != "C"):
            motif = 7
        elif in_ring and ri.NumBondRings(b.GetIdx()) >= 2:
            motif = 7

        en_diff = abs(PAULING_EN.get(su, 2.50) - PAULING_EN.get(sv, 2.50))
        en_bin = 0 if en_diff < 0.15 else 1 if en_diff < 0.45 else 2 if en_diff < 0.75 else 3 if en_diff < 1.10 else 4
        out[idx] = (btype, is_conj, in_ring, min_ring, is_rot, pol, motif, en_bin)
    return out


def _connected_components_bitmask(mask: int, adj_masks: list[int]) -> list[int]:
    rem = mask
    comps: list[int] = []
    while rem:
        lsb = rem & -rem
        comp, frontier = lsb, lsb
        while frontier:
            nxt, f = 0, frontier
            while f:
                b = f & -f
                f ^= b
                nxt |= adj_masks[b.bit_length() - 1]
            nxt &= rem & ~comp
            comp |= nxt
            frontier = nxt
        comps.append(comp)
        rem &= ~comp
    return comps


def enumerate_connected_subgraphs_dag(
    mol,
    max_depth: int = 3,
    max_broken_bonds: int = 6,
    pool_cap: int | None = None,
) -> dict[str, Any]:
    """Enumerate connected subgraphs up to `max_depth` steps and contract into a cleavage DAG."""
    _, _, _, _, bond_score_base = _rdkit_maps()
    n = mol.GetNumAtoms()
    if pool_cap is None:
        pool_cap = DAG_CAP_LARGE if n > DAG_HA_THRESH else DAG_CAP_SMALL

    adj_masks = [0] * n
    bonds_info: list[tuple[int, int, float]] = []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj_masks[u] |= 1 << v
        adj_masks[v] |= 1 << u
        sc = bond_score_base.get(b.GetBondType(), 1.0)
        if b.IsInRing():
            sc += 1.0
        if b.GetBeginAtom().GetSymbol() != b.GetEndAtom().GetSymbol():
            sc *= 0.85
        bonds_info.append((u, v, sc))

    atom_mass_h = np.array(
        [ELEM_MASS_BY_SYM.get(a.GetSymbol(), 12.0) + a.GetTotalNumHs() * H_MASS for a in mol.GetAtoms()],
        dtype=np.float64,
    )
    atom_hs = np.array([a.GetTotalNumHs() for a in mol.GetAtoms()], dtype=np.int32)

    full_mask = (1 << n) - 1
    mask_to_id: dict[int, int] = {full_mask: 0}
    masks_list, depths_list, scores_list, broken_list = [full_mask], [0], [0.0], [0]
    parents_list: list[set[int]] = [set()]

    queue: deque[int] = deque([0])
    max_raw = max(pool_cap * 4, 2048)
    while queue and len(masks_list) < max_raw:
        pid = queue.popleft()
        pm, pdep = masks_list[pid], depths_list[pid]
        if pdep >= max_depth or pm.bit_count() <= 1:
            continue
        rem = pm
        while rem:
            bit = rem & -rem
            rem ^= bit
            sub = pm ^ bit
            if sub == 0:
                continue
            for comp in _connected_components_bitmask(sub, adj_masks):
                cut_cnt, cut_sc = 0, 0.0
                for u, v, bsc in bonds_info:
                    if ((comp >> u) & 1) != ((comp >> v) & 1):
                        cut_cnt += 1
                        cut_sc += bsc
                if cut_cnt > max_broken_bonds:
                    continue
                cid = mask_to_id.get(comp)
                if cid is None:
                    cid = len(masks_list)
                    mask_to_id[comp] = cid
                    masks_list.append(comp)
                    depths_list.append(pdep + 1)
                    scores_list.append(cut_sc)
                    broken_list.append(cut_cnt)
                    parents_list.append({pid})
                    if pdep + 1 < max_depth:
                        queue.append(cid)
                else:
                    parents_list[cid].add(pid)
                    if cut_sc < scores_list[cid]:
                        scores_list[cid] = cut_sc
                        depths_list[cid] = min(depths_list[cid], pdep + 1)

    f_tot = len(masks_list)
    nat_all = np.array([m.bit_count() for m in masks_list], dtype=np.int32)
    sc_all = np.asarray(scores_list, dtype=np.float32)
    dep_all = np.asarray(depths_list, dtype=np.uint8)
    brk_all = np.asarray(broken_list, dtype=np.uint8)

    order = np.lexsort((-nat_all, sc_all))
    k = min(pool_cap, f_tot)
    o_k = order[:k]

    pmask = np.zeros((k, 16), dtype=np.uint8)
    mass0 = np.zeros(k, dtype=np.float64)
    shift_lo = np.zeros(k, dtype=np.int8)
    shift_hi = np.zeros(k, dtype=np.int8)
    for loc_i, orig_i in enumerate(o_k):
        m_int = masks_list[int(orig_i)]
        pmask[loc_i] = np.frombuffer(m_int.to_bytes(16, "little"), dtype=np.uint8)
        bits = np.unpackbits(pmask[loc_i], bitorder="little")[:n].astype(bool)
        mass0[loc_i] = float(atom_mass_h[bits].sum())
        max_h_loss = min(6, int(atom_hs[bits].sum()), int(brk_all[orig_i]) + 2)
        max_h_gain = min(6, int(brk_all[orig_i]) + 1)
        shift_lo[loc_i] = -max_h_loss
        shift_hi[loc_i] = max_h_gain

    pos = np.full(f_tot, -1, dtype=np.int64)
    pos[o_k] = np.arange(k)
    s_edges, d_edges, h_edges = [], [], []
    for c in o_k[1:]:
        seen, front, hop = set(), set(parents_list[int(c)]), 1
        while front:
            nxt = set()
            for q in front:
                if q in seen:
                    continue
                seen.add(q)
                if pos[q] >= 0:
                    s_edges.append(pos[q])
                    d_edges.append(pos[int(c)])
                    h_edges.append(hop)
                else:
                    nxt.update(parents_list[q])
            front, hop = nxt - seen, hop + 1

    w = pmask.view(np.uint64)
    bits_mat = np.unpackbits(pmask, axis=1, bitorder="little")[:, :n]
    adj = np.zeros((n, n), dtype=np.int16)
    for u, v, _ in bonds_info:
        adj[u, v] = 1
        adj[v, u] = 1
    bd = ((bits_mat.astype(np.int16) @ adj) > 0) & (bits_mat == 0)
    bw = np.packbits(np.pad(bd, ((0, 0), (0, 128 - n))), axis=1, bitorder="little").view(np.uint64)
    sub = ((w[None, :, :] & ~w[:, None, :]) == 0).all(-1)
    x = bw[None, :, :] & w[:, None, :]
    nz = (x != 0).sum(-1)
    one = (nz == 1) & ((x & (x - np.uint64(1))) == 0).all(-1)
    ok = sub & one
    ok[:, 0] = False
    p_s, c_s = np.nonzero(ok)

    s_all = np.r_[np.array(s_edges, np.int64), p_s]
    d_all = np.r_[np.array(d_edges, np.int64), c_s]
    h_all = np.r_[np.array(h_edges, np.int64), np.ones(len(p_s), np.int64)]
    if len(s_all):
        key = s_all * 4096 + d_all
        o2 = np.lexsort((h_all, key))
        keep = np.r_[True, key[o2][1:] != key[o2][:-1]]
        s_all, d_all, h_all = s_all[o2][keep], d_all[o2][keep], h_all[o2][keep]

    return {
        "total": int(f_tot),
        "amass": atom_mass_h,
        "pool": {
            "mask": pmask,
            "nat": nat_all[o_k].astype(np.uint8),
            "mass0": mass0,
            "shift_lo": shift_lo,
            "shift_hi": shift_hi,
            "score": sc_all[o_k],
            "depth": dep_all[o_k],
            "broken": brk_all[o_k],
        },
        "edge_src": s_all.astype(np.int16),
        "edge_dst": d_all.astype(np.int16),
        "edge_hops": h_all.astype(np.uint8),
    }


def featurize_molecule(smiles: str, max_depth: int = 3, max_broken_bonds: int = 6) -> dict[str, Any] | None:
    """Featurize a SMILES string into PathDAG graph inputs and a cleavage DAG."""
    chem, _, hyb_map, _, _ = _rdkit_maps()
    mol = chem.MolFromSmiles(smiles)
    if mol is None or not (1 < mol.GetNumAtoms() <= MAX_ATOMS):
        return None
    can = chem.MolToSmiles(chem.RemoveHs(mol), canonical=True)
    mol = chem.MolFromSmiles(can)
    if mol is None or not (1 < mol.GetNumAtoms() <= MAX_ATOMS):
        return None

    ri = mol.GetRingInfo()
    af = np.array(
        [
            [
                EL_TO_IDX.get(a.GetSymbol(), 12),
                int(a.GetIsAromatic()),
                min(a.GetDegree(), 15),
                a.GetTotalNumHs(),
                min(max(a.GetFormalCharge() + 2, 0), 5),
                int(a.IsInRing()),
                min(ri.MinAtomRingSize(a.GetIdx()), 15) if a.IsInRing() else 0,
                hyb_map.get(a.GetHybridization(), 0),
            ]
            for a in mol.GetAtoms()
        ],
        dtype=np.uint8,
    )
    bonds = np.array([[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()], dtype=np.int16).reshape(-1, 2)
    bf = compute_bond_physics_8d(mol)
    spd = np.minimum(chem.GetDistanceMatrix(mol), 15).astype(np.uint8)
    dag = enumerate_connected_subgraphs_dag(mol, max_depth=max_depth, max_broken_bonds=max_broken_bonds)
    return {
        "atom_feat": af,
        "amass": dag["amass"],
        "bonds": bonds,
        "bond_feat": bf,
        "spd": spd.ravel(),
        "total": dag["total"],
        "pool": dag["pool"],
        "edge_src": dag["edge_src"],
        "edge_dst": dag["edge_dst"],
        "edge_hops": dag["edge_hops"],
    }
