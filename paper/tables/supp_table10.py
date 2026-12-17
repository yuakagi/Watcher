"""Supplementary Table 10: treatment groups for downstream prediction (and the definitions of Supplementary Table 11)"""

import os
import csv
import numpy as np
from ..paths import TABLES
from ..analysis.treatment_labs import DRUGS, PAIRS, THRESHOLD
from ..analysis.treatment_gru import GROUPS

GROUP_LABELS = {
    "antibacterial": "Antibacterials",
    "electrolyte_solution": "Isotonic crystalloids",
    "systemic_corticosteroid": "Systemic corticosteroids",
    "loop_diuretic": "Loop diuretics",
    "insulin": "Insulin",
    "anticoagulant": "Anticoagulants",
    "ffp": "FFP",
    "prbc": "PRBC",
    "pltc": "PLTC",
    "nsaid": "NSAIDs",
    "opioid": "Opioid analgesics",
    "antiemetic": "Antiemetics",
    "acid_suppressant": "Acid suppressants",
    "antipsychotic": "Antipsychotics",
    "vasopressor": "Vasopressors",
}
EXCLUDED_NAMES = {"B01AB02": "antithrombin", "N05AN": "lithium"}
GROUP_NOTES = {
    "antibacterial": "Antibacterials for systemic use",
    "electrolyte_solution": (
        "Electrolyte solutions without carbohydrate, mainly saline and Ringer’s "
        "solutions; small volumes used to dissolve drugs or flush lines are not "
        "distinguished"
    ),
    "systemic_corticosteroid": "Glucocorticoids",
    "anticoagulant": "Heparin for catheter locks is not distinguished",
    "ffp": "Fresh frozen plasma",
    "prbc": "Packed red blood cells",
    "pltc": "Platelet concentrate",
    "nsaid": "Systemic NSAIDs",
    "opioid": "Includes fentanyl and remifentanil",
    "antiemetic": "Includes metoclopramide and domperidone",
    "acid_suppressant": "H2-receptor antagonists and proton-pump inhibitors",
    "vasopressor": "Noradrenaline, dopamine, adrenaline, phenylephrine and vasopressin",
}
LAB_NAMES = {
    "Hb": ("Hemoglobin", "g/dL"),
    "Plt": ("Platelet count", "×10⁴/µL"),
    "K": ("Potassium", "mmol/L"),
    "Mg": ("Magnesium", "mg/dL"),
    "P": ("Phosphate", "mg/dL"),
    "Glu": ("Glucose", "mg/dL"),
    "CRP": ("C-reactive protein", "mg/dL"),
}
TREATMENT_NAMES = {
    "RBC": "Red cell transfusion (PRBC)",
    "PLT": "Platelet transfusion",
    "K_supp": "Potassium replacement",
    "K_lower": "Potassium binders",
    "Mg_supp": "Magnesium replacement",
    "P_supp": "Phosphate replacement",
    "insulin": "Insulin",
    "antibiotic": "Antibacterials for systemic use",
}


def _write(rows: list, name: str):
    """Writes one table as CSV."""
    path = os.path.join(TABLES, f"{name}.csv")
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"{name} -> {path}")


def _comparison(low, high, unit: str) -> str:
    """Formats the comparison range of a pair."""
    if high == np.inf:
        return f"≥ {low} {unit}"
    if low == -np.inf:
        return f"< {high} {unit}"
    return f"{low} to < {high} {unit}"


def make_supplementary_table10():
    """Makes the table of the treatment groups."""
    rows = [
        [
            "Treatment group",
            "ATC codes included (prefix match)",
            "Excluded",
            "Note",
        ]
    ]
    for group, (include, exclude) in GROUPS.items():
        excluded = ", ".join(f"{c} ({EXCLUDED_NAMES[c]})" for c in exclude) or "—"
        rows.append(
            [
                GROUP_LABELS[group],
                ", ".join(include),
                excluded,
                GROUP_NOTES.get(group, ""),
            ]
        )
    _write(rows, "SupplementaryTable10")


def make_supplementary_table11():
    """Makes the table of the laboratory-treatment pairs."""
    rows = [
        [
            "Pair",
            "Laboratory condition",
            "Treatment",
            "ATC codes of the treatment (prefix match)",
            "Comparison range (Supplementary Figure 17a)",
        ]
    ]
    for number, (pair, (lab, _, drug, (low, high), direction)) in enumerate(
        PAIRS.items(), 1
    ):
        name, unit = LAB_NAMES[lab]
        sign = "<" if direction == "low" else ">"
        rows.append(
            [
                str(number),
                f"{name} {sign} {THRESHOLD[pair]} {unit}",
                TREATMENT_NAMES[drug],
                ", ".join(DRUGS[drug]),
                _comparison(low, high, unit),
            ]
        )
    _write(rows, "SupplementaryTable11")


def main():
    """Draws the figure or writes the table."""
    make_supplementary_table10()
