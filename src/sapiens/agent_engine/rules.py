"""Bidirectional physical design rules (Rule 1 & Rule 2) and experimental validation stats.

Rule 1 (Hydrophobic anchor / assembly gate):
    Terminal position P7 = Ile (`I`). Validated prospectively via Group O (manuscript cohort
    label for `P7 I -> L` single-point constitutional isomer ablations; 7/7 active parents drop).

Rule 2 (Steric-clamp pocket / catalysis corridor):
    Given a Zn2+-binding `H-X-H` register (P2=H, P4=H), the summed van der Waals
    volume of the four flanking residues V(P1 + P3 + P5 + P6) lies in `[640, 700] A^3`.
    Validated via strictly fixed `P7 = Ile` single-mutation (`H = 1`, Hamming distance 1) pairs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from scipy.stats import binomtest, wilcoxon

from sapiens.paths import CATALYSIS_DIR

# Harpaz, Gerstein & Chothia (Structure 2, 641-649, 1994) / Tsai residue volumes (A^3),
# matching Supplementary Table [S7] and Fig. 4. Note that constitutional isomers I (168.8)
# and L (167.9 A^3) differ by only 0.9 A^3, so Group O (P7 I -> L) isolates packing geometry
# at constant molecular weight and nearly identical volume.
RESIDUE_VOLUME_A3: dict[str, float] = {
    "A": 91.5, "C": 117.7, "D": 124.5, "E": 155.1, "F": 203.4,
    "G": 66.4, "H": 167.3, "I": 168.8, "K": 171.3, "L": 167.9,
    "M": 170.8, "N": 135.2, "P": 129.3, "Q": 161.1, "R": 202.0,
    "S": 99.1, "T": 122.1, "V": 141.7, "W": 237.6, "Y": 203.6,
}

RULE2_MIN_A3: float = 640.0
RULE2_MAX_A3: float = 700.0


def annotate_sequence_rules(sequence: str) -> dict[str, object]:
    """Compute Rule 1 (P7=Ile) and Rule 2 (H-X-H register & V(P1+P3+P5+P6) in [640, 700] A^3).

    Returns `None` flags for non-heptapeptide sequences. Raises `ValueError` if a
    heptapeptide contains an unknown non-canonical amino-acid code.
    """
    seq = sequence.strip().upper()
    if len(seq) != 7:
        return {
            "rule1_p7_ile": None,
            "rule2_hxh_motif": None,
            "v_flank_A3": None,
            "rule2_in_corridor": None,
            "both_rules": None,
        }
    unknown = [aa for aa in seq if aa not in RESIDUE_VOLUME_A3]
    if unknown:
        raise ValueError(f"Unsupported amino acid(s) {unknown} in sequence '{seq}'.")

    # 0-based indices 0, 2, 4, 5 correspond to 1-based P1, P3, P5, P6; 1, 3 -> P2, P4; 6 -> P7.
    v_p13 = RESIDUE_VOLUME_A3[seq[0]] + RESIDUE_VOLUME_A3[seq[2]]
    v_p56 = RESIDUE_VOLUME_A3[seq[4]] + RESIDUE_VOLUME_A3[seq[5]]
    v_tot = round(v_p13 + v_p56, 1)
    r1 = seq[6] == "I"
    hxh = seq[1] == "H" and seq[3] == "H"
    r2 = hxh and (RULE2_MIN_A3 <= v_tot <= RULE2_MAX_A3)
    return {
        "rule1_p7_ile": r1,
        "rule2_hxh_motif": hxh,
        "v_flank_A3": v_tot,
        "rule2_in_corridor": r2,
        "both_rules": r1 and r2,
    }


def summarize_rule_validation(catalysis_dir: Path | None = None) -> dict[str, Any]:
    """Recompute Group O (`P7 I -> L`) and fixed-`P7=I` Rule 2 single-mutation statistics."""
    cdir = catalysis_dir or CATALYSIS_DIR
    go = pd.read_csv(cdir / "group_o_pairs.csv")
    go_dropped = int(
        ((~go["mutant_estimable"]) | (go["mutant_eff_M_1_s_1"] < go["parent_eff_M_1_s_1"])).sum()
    )
    go_ne = int((~go["mutant_estimable"]).sum())

    r2 = pd.read_csv(cdir / "rule2_p7i_matched_pairs.csv")
    directions: dict[str, Any] = {}
    for direction in ("<640", ">700"):
        sub = r2[r2["direction"] == direction]
        # Aggregate per unique parent to avoid pseudoreplication from multi-mutant parents.
        # Non-estimable (below-detection) mutants are imputed as 0.0 M^-1 s^-1 before averaging.
        par_agg = sub.groupby("parent_id").agg(
            parent_eff=("parent_eff_M_1_s_1", "first"),
            mean_mut_eff=("mutant_eff_M_1_s_1", lambda s: s.fillna(0.0).mean()),
        )
        n_par = int(len(par_agg))
        # Strict `<` counts exact ties as non-drops.
        n_par_drop = int((par_agg["mean_mut_eff"] < par_agg["parent_eff"]).sum())
        p_sign = float(binomtest(n_par_drop, n_par, p=0.5, alternative="greater").pvalue)
        # Primary manuscript test: two-sided paired Wilcoxon signed-rank across unique parents.
        p_wilc = float(wilcoxon(par_agg["parent_eff"], par_agg["mean_mut_eff"]).pvalue)
        directions[direction] = {
            "unique_parents": n_par,
            "parents_dropped": n_par_drop,
            "total_pairs": int(len(sub)),
            "pairs_dropped": int(sub["dropped"].sum()),
            "paired_wilcoxon_p_two_sided": p_wilc,
            "one_sided_sign_p": p_sign,
        }

    return {
        "rule1_group_o": {
            "n_pairs": int(len(go)),
            "n_dropped": go_dropped,
            "n_non_estimable": go_ne,
        },
        "rule2_p7i_matched": directions,
    }
