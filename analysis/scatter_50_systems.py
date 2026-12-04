"""Supplementary Figure S2: missed biomarkers vs false positives on the 341 held-out records, all 50 systems.

    BMO_RERUN_DIR=/path/to/rerun_results python3 analysis/scatter_50_systems.py

writes misses_false_alarms.pdf/.png and misses_false_alarms_50.csv into BMO_FIG_OUT (default: figures/)."""
import os, pathlib, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
R = pathlib.Path(os.environ.get("BMO_RERUN_DIR", HERE.parent.parent.parent / "rerun_results"))
OUT = pathlib.Path(os.environ.get("BMO_FIG_OUT", HERE.parent / "figures")); OUT.mkdir(exist_ok=True)
m = pd.read_csv(R / "tables/MASTER_test_all_systems_full.csv")
rows = [(s, {"Transformer": "Fine-tuned encoder", "Prompt-based": "Prompted"}.get(t, "Classical"), fn, fp)
        for s, t, fn, fp in zip(m.System, m.Tier, m.FN, m.FP)]
q = pd.read_csv(R / "outputs/prompt_llm/claude/qwen38_claude_test_metrics.csv")
rows += [(s, "Prompted", a, b) for s, a, b in zip(q.System, q.missed, q.false_alarms)]
c = pd.read_csv(R / "outputs/prompt_llm/claude_reasoning/summary_high.csv")
rows += [({"claude-opus-5-5": "Claude Opus 5.5 (reasoning)", "claude-fable-5-2": "Claude Fable 5.2 (reasoning)"}[s], "Prompted", a, b)
         for s, a, b in zip(c.Model, c.missed_biomarkers, c.false_alarms)]
t = pd.read_csv(R / "outputs/prompt_llm/qwen38_thinking/summary.csv")
rows += [("Qwen3.8-27B (reasoning)", "Prompted", int(t.missed_biomarkers[0]), int(t.false_alarms[0]))]
g = pd.read_csv(R / "outputs/prompt_llm/grok/grok_summary.csv")
rows += [(n, "Prompted", int(a), int(b)) for n, a, b in zip(g.system, g.test_fn, g.test_fp)]
d = pd.DataFrame(rows, columns=["system", "group", "missed", "false_alarms"])
assert len(d) == 50 and d.system.is_unique, len(d)
assert d.query("missed == 0 and false_alarms <= 10").system.tolist() == ["BiomedBERT-large"]
d.to_csv(OUT / "misses_false_alarms_50.csv", index=False)
from matplotlib.transforms import offset_copy
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8})
fig, ax = plt.subplots(figsize=(6.8, 5.0))
sty = {"Classical": ("s", "#4C72B0"), "Fine-tuned encoder": ("o", "#C44E52"), "Prompted": ("^", "#55A868")}
order = list(sty)
# systems that share a position are drawn side by side (6 pt apart) instead of on top of each other
d["k"] = d.groupby(["false_alarms", "missed"]).cumcount(); d["n"] = d.groupby(["false_alarms", "missed"]).system.transform("size")
LABELLED = ["Grok 4.20", "Claude Opus 5.5 (reasoning)", "Claude Fable 5.2 (reasoning)", "Qwen3.8-27B (tuned threshold)", "BioLinkBERT",
            "BiomedBERT-large", "OpenBioLLM-8B"]
d["lab"] = ~d.system.isin(LABELLED)   # a labelled system is drawn first (leftmost) at a shared position, next to its label
d = d.sort_values(["false_alarms", "missed", "lab", "group", "system"]).assign(k=lambda x: x.groupby(["false_alarms", "missed"]).cumcount())
for r in d.itertuples():
    mk, col = sty[r.group]; dx = (r.k - (r.n - 1) / 2) * 4.6
    hl = r.system == "BiomedBERT-large"
    ax.scatter([r.false_alarms], [r.missed], marker=mk, s=64 if hl else 28, facecolor=col, edgecolor="black",
               linewidth=1.1 if hl else 0.5, zorder=4 if hl else 3, transform=offset_copy(ax.transData, fig, x=dx, y=0, units="points"))
for g, (mk, col) in sty.items():
    ax.scatter([], [], marker=mk, s=34, facecolor=col, edgecolor="black", linewidth=0.5, label=f"{g} ({(d.group == g).sum()})")
ax.set_xscale("symlog", linthresh=1, linscale=0.6); ax.set_yscale("symlog", linthresh=1, linscale=0.35)
ax.set_xlim(-60, 220); ax.set_ylim(-0.3, 75)
ax.set_xticks([0, 1, 2, 5, 10, 20, 50, 100]); ax.set_xticklabels(["0", "1", "2", "5", "10", "20", "50", "100"])
ax.set_yticks([0, 1, 2, 5, 10, 20, 50]); ax.set_yticklabels(["0", "1", "2", "5", "10", "20", "50"])
ax.minorticks_off()
ax.set_xlabel("False positives (of 232 non-biomarker outcomes)"); ax.set_ylabel("Missed biomarkers (of 109)")
ax.grid(True, color="0.92", lw=0.6, zorder=0)
for side in ("top", "right"): ax.spines[side].set_visible(False)
# labels: systems at 0 false positives are named in the empty band to their left; the others in clear space
def note(sys_, xy, ha="right", va="center"):
    r = d[d.system == sys_].iloc[0]; name = sys_.replace(" (tuned threshold)", ", tuned cut-off")
    dx = (r.k - (r.n - 1) / 2) * 4.6   # end the leader on this system's own marker, not the middle of a shared position
    ax.annotate(name, (r.false_alarms, r.missed), xycoords=offset_copy(ax.transData, fig, x=dx, y=0, units="points"),
                xytext=xy, textcoords=ax.transData, ha=ha, va=va, fontsize=8,
                arrowprops=dict(arrowstyle="-", lw=0.5, color="0.45", shrinkA=1, shrinkB=5))
note("Claude Opus 5.5 (reasoning)", (-0.4, 8)); note("Claude Fable 5.2 (reasoning)", (-0.4, 5))
note("Qwen3.8-27B (tuned threshold)", (-0.4, 2)); note("BioLinkBERT", (-0.4, 1)); note("Grok 4.20", (-0.4, 3))
note("BiomedBERT-large", (4.0, 0), ha="left"); note("OpenBioLLM-8B", (50, 0.6), ha="right")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, frameon=False, fontsize=8.5, handletextpad=0.3, columnspacing=1.6)
fig.tight_layout(); fig.savefig(OUT / "misses_false_alarms.pdf"); fig.savefig(OUT / "misses_false_alarms.png", dpi=200)
print(d.sort_values(["missed", "false_alarms"]).head(12).to_string(index=False))
