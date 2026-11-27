"""Draws the lab's pictures from the two data files (needs numpy, pandas, scikit-learn, matplotlib).
usage: python tools/make_art.py   (from the lab folder; writes img/*.png)"""
import os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "img")
os.makedirs(OUT, exist_ok=True)
PLUM, RUST, TEAL, GOLD, PAPER, SOFT, GREY = "#33202E", "#B4513A", "#2F6F73", "#D9A441", "#FAF7F5", "#F1E9E6", "#A89AA2"
CULT = [TEAL, GOLD, RUST]
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": GREY, "axes.labelcolor": PLUM,
                     "xtick.color": "#6A5A63", "ytick.color": "#6A5A63", "axes.titleweight": "bold", "axes.titlecolor": PLUM})

df = pd.read_csv(os.path.join(HERE, "data", "wine.csv"))
X, y = df.drop(columns="cultivar"), df["cultivar"].values
Xs = StandardScaler().fit_transform(X)
pca = PCA(2).fit(Xs); Z = pca.transform(Xs)
if pca.components_[0][X.columns.get_loc("flavanoids")] < 0: Z[:, 0] *= -1; pca.components_[0] *= -1
full = PCA().fit(Xs); evr = full.explained_variance_ratio_
dg = pd.read_csv(os.path.join(HERE, "data", "digits.csv"))
D, lab = dg.drop(columns="digit").values.astype(float), dg["digit"].values


def canvas(w, h):
    return plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=PAPER)


def axes(fig, rect=(0.06, 0.14, 0.9, 0.76)):
    ax = fig.add_axes(rect, facecolor=PAPER)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    return ax


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), facecolor=fig.get_facecolor(), dpi=100)
    plt.close(fig)


def wine_scatter(ax, s=28, alpha=0.8):
    for c in (1, 2, 3):
        m = y == c
        ax.scatter(Z[m, 0], Z[m, 1], s=s, alpha=alpha, color=CULT[c - 1], edgecolor="white", linewidth=0.5, label="cultivar %d" % c)


# hero: the wine cloud on its two principal axes
fig = canvas(1200, 460); ax = fig.add_axes((0, 0, 1, 1), facecolor=PAPER); bare(ax)
wine_scatter(ax, s=60, alpha=0.85)
ax.annotate("", xy=(4.6, 0), xytext=(-4.6, 0), arrowprops=dict(arrowstyle="-|>", color=PLUM, lw=2.2))
ax.annotate("", xy=(0, 3.6), xytext=(0, -3.6), arrowprops=dict(arrowstyle="-|>", color=PLUM, lw=1.6))
ax.text(4.7, 0.15, "PC1", color=PLUM, fontsize=16, fontweight="bold")
ax.text(0.12, 3.5, "PC2", color=PLUM, fontsize=14, fontweight="bold")
ax.set_xlim(-17, 5.6); ax.set_ylim(-4.2, 4.2)
ax.text(-16.6, 0.5, "13 measurements → 2 components", fontsize=26, color=PLUM, fontweight="bold")
ax.text(-16.6, -0.6, "178 wines, three cultivars:\n55% of the variance on one flat map", fontsize=17, color="#6A5A63")
save(fig, "hero.png")

# 1: correlation heatmap
fig = canvas(900, 300); ax = fig.add_axes((0.36, 0.04, 0.28, 0.92)); bare(ax)
ax.imshow(X.corr().values, cmap="RdBu_r", vmin=-1, vmax=1)
save(fig, "act1.png")

# 2: variances on a log scale
fig = canvas(900, 300); ax = axes(fig, (0.26, 0.16, 0.7, 0.78))
v = X.var().sort_values()
ax.barh(v.index, v.values, color=[RUST if n == "proline" else TEAL for n in v.index])
ax.set_xscale("log"); ax.tick_params(labelsize=8); ax.set_xlabel("variance (log scale)")
save(fig, "act2.png")

# 3: eigenvalues
fig = canvas(900, 300); ax = axes(fig)
ev = full.explained_variance_
ax.bar(range(1, 14), ev, color=[TEAL if e > 1 else GREY for e in ev])
ax.axhline(1, color=RUST, ls="--"); ax.set_xticks(range(1, 14)); ax.set_ylabel("eigenvalue")
ax.text(9, 3.2, "C v = λ v", fontsize=22, color=PLUM, fontweight="bold")
save(fig, "act3.png")

# 4: projection of a 2-D slice onto a direction
fig = canvas(900, 300); ax = fig.add_axes((0.02, 0.02, 0.96, 0.96), facecolor=PAPER); bare(ax)
a, b = Xs[:, X.columns.get_loc("total_phenols")], Xs[:, X.columns.get_loc("flavanoids")]
u = np.array([1, 1]) / np.sqrt(2); t = a * u[0] + b * u[1]
for i in range(0, 178, 3): ax.plot([a[i], t[i] * u[0]], [b[i], t[i] * u[1]], color=GREY, lw=0.6)
ax.scatter(a, b, s=14, color=TEAL); ax.scatter(t * u[0], t * u[1], s=10, color=RUST)
ax.plot([-3.2, 3.2], [-3.2, 3.2], color=PLUM, lw=2)
ax.set_aspect("equal"); ax.set_xlim(-8, 8); ax.set_ylim(-3.6, 3.8)
ax.text(-7.8, 2.6, "scores = X_s @ W", fontsize=18, color=PLUM, fontweight="bold")
save(fig, "act4.png")

# 5: scree plot
fig = canvas(900, 300); ax = axes(fig)
ax.bar(range(1, 14), evr, color=TEAL); ax.plot(range(1, 14), np.cumsum(evr), marker="o", color=RUST)
ax.axhline(0.9, color=PLUM, ls="--", lw=1); ax.set_xticks(range(1, 14)); ax.set_ylim(0, 1.05)
save(fig, "act5.png")

# 6: the map with centroids
fig = canvas(900, 300); ax = fig.add_axes((0, 0, 1, 1), facecolor=PAPER); bare(ax)
wine_scatter(ax, s=26)
for c in (1, 2, 3): ax.scatter(*Z[y == c].mean(axis=0), marker="X", s=220, color=PLUM, edgecolor="white")
ax.scatter(-2.3, 1.6, marker="*", s=420, color="#D62828", edgecolor="white")
ax.set_xlim(-8, 5.5); ax.set_ylim(-4.2, 4.2)
save(fig, "act6.png")

# 7: biplot arrows
fig = canvas(900, 300); ax = fig.add_axes((0, 0, 1, 1), facecolor=PAPER); bare(ax)
ax.scatter(Z[:, 0], Z[:, 1], s=12, c=[CULT[c - 1] for c in y], alpha=0.25)
for name, (p, q) in zip(X.columns, pca.components_.T):
    ax.annotate("", xy=(5 * p, 5 * q), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=RUST, lw=1.4))
    if abs(p) + abs(q) > 0.45: ax.text(5.4 * p, 5.4 * q, name, fontsize=8, color=PLUM, ha="center")
ax.set_xlim(-7.5, 5.5); ax.set_ylim(-3.5, 3.6)
save(fig, "act7.png")

# 8: pipeline boxes
fig = canvas(900, 300); ax = fig.add_axes((0, 0, 1, 1), facecolor=PAPER); bare(ax); ax.set_xlim(0, 9); ax.set_ylim(0, 3)
for i, (t, col) in enumerate([("StandardScaler", TEAL), ("PCA(2)", RUST), ("Logistic\nRegression", PLUM)]):
    ax.add_patch(plt.Rectangle((0.5 + i * 2.9, 0.9), 2.2, 1.2, color=col, alpha=0.95))
    ax.text(1.6 + i * 2.9, 1.5, t, color="white", fontsize=15, ha="center", va="center", fontweight="bold")
    if i < 2: ax.annotate("", xy=(3.35 + i * 2.9, 1.5), xytext=(2.75 + i * 2.9, 1.5), arrowprops=dict(arrowstyle="-|>", color=PLUM, lw=2))
ax.text(4.5, 0.45, "fit on the training wines only", ha="center", fontsize=13, color="#6A5A63")
save(fig, "act8.png")

# 9: digits and reconstructions
fig = canvas(900, 300)
p20 = PCA(20).fit(D); R = p20.inverse_transform(p20.transform(D))
for i in range(8):
    for r, src in enumerate((D, R)):
        a = fig.add_axes((0.04 + i * 0.118, 0.53 - r * 0.47, 0.1, 0.42)); bare(a)
        a.imshow(src[i].reshape(8, 8), cmap="gray_r", vmin=0, vmax=16)
save(fig, "act9.png")

# 10: validation curve
fig = canvas(900, 300); ax = axes(fig)
Dtr, Dte, ltr, lte = train_test_split(D, lab, test_size=0.25, stratify=lab, random_state=42)
ks = [2, 5, 10, 20, 30, 40]
g = GridSearchCV(make_pipeline(PCA(random_state=42), KNeighborsClassifier()), {"pca__n_components": ks}, cv=5).fit(Dtr, ltr)
cv = g.cv_results_["mean_test_score"]
ax.plot(ks, cv, marker="o", color=TEAL, lw=2.5); ax.scatter([ks[int(np.argmax(cv))]], [cv.max()], s=180, color=RUST, zorder=3)
ax.set_xlabel("number of components"); ax.set_ylabel("CV accuracy")
save(fig, "act10.png")

# summary: map + scree side by side
fig = canvas(900, 600)
ax = fig.add_axes((0.04, 0.08, 0.55, 0.84), facecolor=PAPER); bare(ax); wine_scatter(ax, s=40)
ax.legend(frameon=False, loc="lower left")
ax2 = axes(fig, (0.66, 0.12, 0.31, 0.76))
ax2.bar(range(1, 14), evr, color=TEAL); ax2.plot(range(1, 14), np.cumsum(evr), marker="o", color=RUST, ms=4)
ax2.set_title("variance explained"); ax2.set_xticks([1, 5, 9, 13])
save(fig, "summary.png")
print("pictures written to", OUT)
