"""Figure 3 (December 2026 revision): BiomedBERT-large's confusion matrix in each of the four experiments.
    BMO_RERUN_DIR=/path/to/rerun_results BMO_NEW_TRIALS_DIR=/path/to/new_trials_test python3 analysis/confusion_matrices.py
writes figures/confusion_matrices.pdf (+ .png, + .csv) into BMO_FIG_OUT (default: the repository's figures/).

Counts are read from the result files, not typed in:
  Exp 1  RUN/outputs/supplement_50/all_50_systems_test.csv   (analysis/supplement_50.py; 341 held-out outcomes)
  Exp 2  NEW/outcomes_2025def_comparison.csv                  (compare_2025_definition_50.py; 2,361 newer outcome lines)
  Exp 3  NEW/eligibility_2025def_comparison.csv               (same; 5,987 eligibility lines)
  Exp 4  CV/comparison.csv                                    (eligibility_cv_compare.py; same lines, retrained, cross-validated)
Cells are shaded by their share of the true class (row percentage) on one blue ramp, light to dark.
"""
import os, pathlib
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

HERE = pathlib.Path(__file__).resolve().parent
RUN = pathlib.Path(os.environ.get("BMO_RERUN_DIR", HERE.parent.parent.parent / "rerun_results"))
NEW = pathlib.Path(os.environ.get("BMO_NEW_TRIALS_DIR", RUN.parent / "Paper/Nov_13_rewrite/new_trials_test"))
CV = pathlib.Path(os.environ.get("BMO_ELIG_CV_DIR", RUN.parent / "Paper/Nov_13_rewrite/eligibility_cv_2026_11_15"))
OUT = pathlib.Path(os.environ.get("BMO_FIG_OUT", HERE.parent / "figures")); OUT.mkdir(exist_ok=True)
REF = "BiomedBERT-large"

a = pd.read_csv(RUN / "outputs/supplement_50/all_50_systems_test.csv").set_index("system").loc[REF]
o = pd.read_csv(NEW / "outcomes_2025def_comparison.csv").set_index("system").loc[REF]
e = pd.read_csv(NEW / "eligibility_2025def_comparison.csv").set_index("system").loc[REF]
c = pd.read_csv(CV / "comparison.csv")
c = c[(c.model == REF) & (c.part == "eligibility") & (c.training == "outcomes + eligibility (CV)")].iloc[0]

# (title, biomarker lines, other lines, missed, false positives)
exps = [("Experiment 1: held-out outcomes", 109, 232, int(a.false_negatives), int(a.false_positives)),
        ("Experiment 2: newer-trial outcomes", 780, 1581, int(o.missed), int(o.fp)),
        ("Experiment 3: eligibility criteria,\ntrained on outcomes only", 373, 5614, int(e.missed), int(e.fp)),
        ("Experiment 4: eligibility criteria,\nretrained with them", int(c.biomarker_lines), int(c.nonbiomarker_lines),
         int(c.missed), int(c.false_pos))]
assert exps[0][3:] == (0, 2) and exps[1][3:] == (43, 95) and exps[2][3:] == (60, 257) and exps[3][1:] == (373, 5614, 33, 33)
pd.DataFrame([dict(experiment=t.replace("\n", " "), found=p - fn, missed=fn, false_positive=fp, set_aside=n - fp)
              for t, p, n, fn, fp in exps]).to_csv(OUT / "confusion_matrices.csv", index=False)

ramp = LinearSegmentedColormap.from_list("blue", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0f4a96"])
INK, INK_ON_DARK, MUTED = "#1f1f1f", "#ffffff", "#5c5c5c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.6))
for ax, (title, P, N, fn, fp) in zip(axes.flat, exps):
    cells = [[(P - fn, P, "true positive"), (fn, P, "false negative\n(missed)")],
             [(fp, N, "false positive"), (N - fp, N, "true negative")]]
    for i, row in enumerate(cells):
        for j, (k, tot, lab) in enumerate(row):
            share = k / tot
            ax.add_patch(Rectangle((j, 1 - i), 1, 1, facecolor=ramp(share), edgecolor="white", linewidth=2))
            ink = INK_ON_DARK if share > 0.55 else INK
            ax.text(j + 0.5, 1 - i + 0.64, f"{k:,}", ha="center", va="center", fontsize=12, fontweight="bold", color=ink)
            ax.text(j + 0.5, 1 - i + 0.28, f"{lab}\n{100 * share:.1f}%", ha="center", va="center", fontsize=7.5,
                    color=ink, linespacing=1.15)
    # the costly cell: a thin dark outline, so it is marked without relying on color
    ax.add_patch(Rectangle((1.03, 1.03), 0.94, 0.94, fill=False, edgecolor=INK, linewidth=1.2, linestyle=(0, (3, 2))))
    ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.set_aspect("equal")
    ax.set_xticks([0.5, 1.5]); ax.set_xticklabels(["Predicted\nbiomarker", "Predicted not\na biomarker"])
    ax.set_yticks([1.5, 0.5]); ax.set_yticklabels([f"Actual\nbiomarker\n({P:,})", f"Actual not\na biomarker\n({N:,})"])
    ax.tick_params(length=0, colors=INK); ax.xaxis.set_ticks_position("top")
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title, fontsize=8.5, color=INK, pad=34, loc="left", fontweight="bold")
fig.text(0.5, 0.01, "Actual = expert label (number of lines); predicted = BiomedBERT-large. Percentages are of the row.\n"
         "Predicted biomarkers go to the expert. Dashed outline: false negatives, biomarkers the expert never sees.", ha="center", fontsize=7, color=MUTED, linespacing=1.4)
fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.2, w_pad=1.5)
fig.savefig(OUT / "confusion_matrices.pdf"); fig.savefig(OUT / "confusion_matrices.png", dpi=300)
print(f"written {OUT / 'confusion_matrices.pdf'}")
