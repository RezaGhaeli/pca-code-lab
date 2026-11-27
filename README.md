# PCA Code Lab: Principal Component Analysis

**Created by [Reza Ghaeli](https://github.com/RezaGhaeli)**

**Live:** https://rezaghaeli.github.io/pca-code-lab/  ·  **Repo:** https://github.com/RezaGhaeli/pca-code-lab

Ten short, auto-graded Python activities on principal component analysis. Students write the code in the
browser, run it, submit it, and get a score, an explanation of every mistake, and the proper code side by
side. Each activity ends with two multiple-choice questions.

| # | Activity | Topic |
|---|---|---|
| 1 | Thirteen Measurements, One Story | correlated features, correlation heatmap |
| 2 | Put Every Measurement on the Same Scale | variances, StandardScaler, why PCA needs scaling |
| 3 | Find the Directions of Most Variance | covariance matrix, eigenvalues and eigenvectors, Kaiser rule |
| 4 | Project the Wines, Then Let scikit-learn Do It | projection (X_s @ W), PCA, sign of a component |
| 5 | How Many Components Are Enough? | explained variance ratio, cumulative share, scree plot, n_components=0.90 |
| 6 | Draw a Map of the Wines | 2-D map, centroids, transforming new data |
| 7 | What Does Each Component Mean? | loadings, orthogonal unit components, biplot |
| 8 | PCA Before a Classifier, Without Leaking | pipelines, train/test split, data leakage |
| 9 | Compress Handwritten Digits | transform / inverse_transform, reconstruction error |
| 10 | Let Cross-Validation Choose k | GridSearchCV over pca__n_components with KNN |

## How it runs

Everything runs in the student's browser with [Pyodide](https://pyodide.org) (Python, NumPy, pandas,
scikit-learn, matplotlib). No installs, no accounts, no server; progress is saved in the browser.
The code is ordinary scikit-learn and runs unchanged in Colab or Jupyter.

## Theory pages

Each activity has an optional **Learn the theory** button that opens a modal with 3–4 short sections: the concept,
formulas, and small examples students can run (▶ Run). "Why?" links on the steps jump to the matching section, and
`#/learn/N` shows the same content as a full page. The content lives in `js/theory.js` and is not graded.

## Data

- `data/wine.csv`: the UCI Wine dataset (178 wines, 13 measurements, 3 cultivars), CC BY 4.0.
- `data/digits.csv`: the UCI Optical Recognition of Handwritten Digits dataset as bundled with scikit-learn
  (1797 images of 8 × 8 pixels), CC BY 4.0.

Both are written by `tools/make_data.py`; the pictures are drawn by `tools/make_art.py`.

## Changing an activity

Edit `js/activities.js` (add a mistake to `tests/mistakes.js` for any new check), then run the
code-lab-builder skill's `verify_lab.js` on this folder before publishing.
