"""Reported numbers from Zhang et al. (2022), Table 5 (span-F1, mean ± std, 5 seeds).

Columns: skill_stl, skill_mtl, knowledge_stl, knowledge_mtl, combined_stl, combined_mtl.
Dev is reported per source. Test is reported only as an average over Big + House + Tech;
the Big subset is not public, so test numbers here are a loose reference only.
"""

COLS = ["skill_stl", "skill_mtl", "knowledge_stl", "knowledge_mtl", "combined_stl", "combined_mtl"]


def _row(*vals):
    return dict(zip(COLS, vals))


DEV = {
    "bert-base-cased": {
        "house": _row((56.83, 1.29), (55.89, 1.90), (55.00, 1.11), (54.05, 1.00), (56.17, 0.92), (55.20, 1.35)),
        "tech": _row((59.05, 0.71), (58.34, 0.75), (64.08, 1.04), (63.77, 1.18), (62.10, 0.67), (61.65, 0.62)),
    },
    "spanbert-base-cased": {
        "house": _row((57.54, 1.08), (57.30, 0.84), (52.01, 1.72), (51.48, 1.01), (55.55, 1.10), (55.09, 0.74)),
        "tech": _row((58.39, 0.46), (58.61, 1.14), (62.68, 0.60), (63.40, 0.93), (61.02, 0.35), (61.56, 0.81)),
    },
    "jobbert-base-cased": {
        "house": _row((59.81, 1.17), (59.97, 0.85), (54.94, 1.15), (54.23, 2.60), (58.02, 0.93), (57.80, 1.50)),
        "tech": _row((59.81, 0.75), (59.36, 0.90), (64.57, 0.42), (63.15, 0.94), (62.69, 0.40), (61.67, 0.90)),
    },
    "jobspanbert-base-cased": {
        "house": _row((59.97, 1.03), (59.62, 0.74), (55.66, 1.51), (53.10, 1.27), (58.37, 1.07), (57.14, 0.56)),
        "tech": _row((60.09, 1.43), (59.48, 0.61), (63.40, 1.51), (63.23, 0.64), (62.09, 0.85), (61.80, 0.54)),
    },
}

TEST_AVG_WITH_BIG = {
    "bert-base-cased": _row((54.34, 0.74), (54.20, 0.68), (62.43, 0.41), (61.66, 0.83), (58.16, 0.47), (57.73, 0.66)),
    "jobbert-base-cased": _row((56.11, 0.49), (55.46, 0.75), (63.88, 0.28), (63.35, 0.30), (59.73, 0.38), (59.18, 0.37)),
    "jobspanbert-base-cased": _row((56.64, 0.83), (56.27, 0.55), (61.06, 0.99), (61.87, 0.55), (58.72, 0.69), (58.90, 0.48)),
}
