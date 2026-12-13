"""Draw architecture / workflow / DFD / use-case diagrams with matplotlib -> reports/figures/diagram_*.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Circle, Ellipse  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "reports" / "figures"
COL = {"app": "#fbe5c4", "ml": "#d3ecd6", "hpc": "#cfe2f4", "data": "#e4e4e4", "user": "#ffffff", "proc": "#fff2cc"}


def box(ax, x, y, w, h, text, kind="app", fs=8, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=COL[kind], ec="#333", lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, a, b, text="", dashed=False, fs=7, off=(0, 0.12)):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#222", ls="--" if dashed else "-"))
    if text:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, fontsize=fs, ha="center", color="#333")


def canvas(w=10.4, h=5.6):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name, dpi=140); plt.close(fig)


# 1 architecture
fig, ax = canvas(10.4, 6)
box(ax, 0.3, 4.6, 1.8, 0.9, "User / browser\nworkload form", "user")
box(ax, 2.8, 4.6, 2.2, 0.9, "Flask app + REST API\nvalidation, CSRF", "app")
box(ax, 5.8, 4.2, 3.8, 1.5, "ML layer (scikit-learn)\nRuntime regression | Risk classifier\n+ heuristic fallback", "ml")
box(ax, 5.8, 2.5, 3.8, 1.0, "Recommendation engine\nconstraints, safety margins, explanations", "ml")
box(ax, 2.8, 2.5, 2.2, 1.0, "SLURM job layer\nscript, sbatch, squeue,\nscontrol/sacct, scancel", "hpc")
box(ax, 0.3, 2.5, 1.9, 1.0, "Benchmark engine\nseq | OpenMP | MPI", "hpc")
box(ax, 2.8, 0.5, 4.0, 1.0, "Results DB (SQLite) + CSV\nworkloads, predictions*, jobs, results,\nruns, model versions", "data")
box(ax, 7.4, 0.5, 2.2, 1.0, "Retraining gate\nfixed validation set", "ml")
arrow(ax, (2.1, 5.05), (2.8, 5.05), "1"); arrow(ax, (5.0, 5.05), (5.8, 5.0), "2")
arrow(ax, (7.7, 4.2), (7.7, 3.5), "3"); arrow(ax, (5.8, 3.0), (5.0, 3.0), "4")
arrow(ax, (2.8, 3.0), (2.2, 3.0), "5", off=(0, 0.15)); arrow(ax, (1.2, 2.5), (3.0, 1.5), "6 measure")
arrow(ax, (3.9, 2.5), (3.9, 1.5), "")
ax.plot([2.8, 2.5, 2.5], [1.0, 1.0, 4.85], "k--", lw=1.2); arrow(ax, (2.5, 4.85), (2.8, 4.85)); ax.text(2.38, 3.9, "7 compare", rotation=90, fontsize=7, va="center")
arrow(ax, (6.8, 1.0), (7.4, 1.0), ""); ax.plot([9.6, 9.85, 9.85], [1.0, 1.0, 4.95], "k--", lw=1.2); arrow(ax, (9.85, 4.95), (9.6, 4.95)); ax.text(9.93, 3.0, "8 retrain", rotation=90, fontsize=7, va="center")
ax.set_title("System architecture and data flow (1 enter, 2 predict, 3 recommend, 4 submit, 5 run, 6 measure, 7 compare, 8 retrain)", fontsize=9)
save(fig, "diagram_architecture.png")

# 2 workflow
fig, ax = canvas(10, 2.4)
steps = [("Predict", "ml"), ("Recommend", "ml"), ("Submit\n(sbatch)", "hpc"), ("Run", "hpc"), ("Measure", "hpc"), ("Compare", "app"), ("Improve\n(gated retrain)", "ml")]
for i, (s, k) in enumerate(steps):
    box(ax, 0.2 + i * 1.4, 0.8, 1.15, 0.9, s, k, fs=8)
    if i < len(steps) - 1:
        arrow(ax, (1.35 + i * 1.4, 1.25), (1.6 + i * 1.4, 1.25))
arrow(ax, (9.3, 0.8), (0.75, 0.8), "", dashed=True)
ax.text(5, 0.45, "feedback: actual runtime and resource usage become new training data", ha="center", fontsize=8, style="italic")
save(fig, "diagram_workflow.png")

# 3 DFD level 0
fig, ax = canvas(10, 4)
box(ax, 0.3, 1.6, 1.8, 0.9, "User /\nResearcher", "user")
ax.add_patch(Circle((5, 2.05), 1.25, fc=COL["proc"], ec="#333", lw=1.2))
ax.text(5, 2.05, "0\nHPC AI Advisor\nSystem", ha="center", va="center", fontsize=9, fontweight="bold")
box(ax, 7.9, 2.9, 1.8, 0.8, "SLURM scheduler\n/ cluster", "hpc")
box(ax, 7.9, 0.5, 1.8, 0.8, "Benchmark\nprograms", "hpc")
arrow(ax, (2.1, 2.3), (3.75, 2.3), "workload", off=(0, 0.12)); arrow(ax, (3.75, 1.8), (2.1, 1.8), "prediction, risk,\nrecommendation, script", off=(0, -0.45))
arrow(ax, (6.1, 2.7), (7.9, 3.2), "job script"); arrow(ax, (7.9, 3.4), (6.2, 2.9), "state, accounting", off=(0.1, 0.25))
arrow(ax, (6.0, 1.5), (7.9, 0.9), "run"); arrow(ax, (7.9, 0.7), (5.9, 1.3), "RESULT line", off=(0, -0.3))
ax.set_title("Level 0 data-flow diagram", fontsize=10)
save(fig, "diagram_dfd0.png")

# 4 DFD level 1
fig, ax = canvas(10, 5.6)
procs = [("1.0\nValidate\ninput", 0.4, 3.9), ("2.0\nPredict\nruntime+risk", 2.7, 3.9), ("3.0\nRecommend\nresources", 5.0, 3.9), ("4.0\nGenerate &\nsubmit job", 7.3, 3.9),
         ("5.0\nMonitor &\nread result", 7.3, 1.9), ("6.0\nCompare &\nstore", 5.0, 1.9), ("7.0\nRetrain\n(gated)", 2.7, 1.9)]
for t, x, y in procs:
    ax.add_patch(Ellipse((x + 0.9, y + 0.55), 1.8, 1.15, fc=COL["proc"], ec="#333", lw=1.1)); ax.text(x + 0.9, y + 0.55, t, ha="center", va="center", fontsize=7.5, fontweight="bold")
box(ax, 0.3, 1.9, 1.9, 0.9, "D1 data/raw CSV\n(measured runs)", "data", fs=7.5); box(ax, 2.7, 0.3, 2.2, 0.8, "D2 SQLite history", "data", fs=8); box(ax, 5.2, 0.3, 2.2, 0.8, "D3 model files\n(versioned)", "data", fs=8)
for a, b in [((2.2, 4.45), (2.7, 4.45)), ((4.5, 4.45), (5.0, 4.45)), ((6.8, 4.45), (7.3, 4.45)), ((8.2, 3.9), (8.2, 3.05)), ((7.3, 2.45), (6.8, 2.45)), ((5.0, 2.45), (4.5, 2.45))]:
    arrow(ax, a, b)
arrow(ax, (3.6, 1.9), (3.6, 1.1)); arrow(ax, (5.9, 1.9), (3.9, 1.1)); arrow(ax, (5.9, 1.1), (4.0, 3.9), "load", dashed=True, off=(0.5, 0)); arrow(ax, (3.1, 2.45), (2.2, 2.35), ""); arrow(ax, (1.2, 2.8), (1.2, 3.9), "")
ax.set_title("Level 1 data-flow diagram", fontsize=10)
save(fig, "diagram_dfd1.png")

# 5 use case
fig, ax = canvas(10, 5.2)
ax.add_patch(FancyBboxPatch((2.6, 0.2), 5.0, 4.8, boxstyle="round,pad=0.02", fc="#f7f9fc", ec="#555")); ax.text(5.1, 4.75, "HPC AI Advisor", ha="center", fontsize=10, fontweight="bold")
for i, t in enumerate(["Enter workload", "Get runtime prediction", "View job risk", "Get resource recommendation", "Review SLURM script", "Submit & monitor job", "Compare actual vs predicted", "Retrain models (gated)"]):
    ax.add_patch(Ellipse((5.1, 4.2 - i * 0.55), 3.6, 0.45, fc="#d3ecd6", ec="#333")); ax.text(5.1, 4.2 - i * 0.55, t, ha="center", va="center", fontsize=8)
for who, y in (("Student /\nresearcher", 3.0), ("Administrator", 1.0)):
    ax.add_patch(Circle((1.2, y + 0.5), 0.2, fc="white", ec="#333")); ax.plot([1.2, 1.2], [y + 0.3, y - 0.1], "k"); ax.text(1.2, y - 0.4, who, ha="center", fontsize=8)
for i in range(7): ax.plot([1.4, 3.3], [3.4, 4.2 - i * 0.55], color="#999", lw=0.8)
for i in (7, 6): ax.plot([1.4, 3.3], [1.4, 4.2 - i * 0.55], color="#999", lw=0.8)
box(ax, 8.3, 2.2, 1.5, 0.8, "SLURM /\ncluster", "hpc", fs=8); ax.plot([7.0, 8.3], [4.2 - 5 * 0.55, 2.6], color="#999", lw=0.8)
save(fig, "diagram_usecase.png")
print("diagrams ok")
