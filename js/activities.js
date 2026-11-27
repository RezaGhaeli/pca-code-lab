/*
   PCA Code Lab: Principal Component Analysis. Ten Python activities.
   Students write lab.py; it runs in the browser (Pyodide). Each check is a Python expression evaluated
   after the student's code ran, in the student's namespace, with trusted helpers in L
   (L.np, L.pd, scikit-learn names including L.PCA, and the lab's own references defined by LAB.pyPrelude
   in config.js: L.wine(), L.WX(), L.Xs(), L.eig(), L.digits(), L.same_cols()).

   Data: data/wine.csv (UCI Wine: 178 wines, 13 chemical measurements, 3 cultivars) and
   data/digits.csv (UCI handwritten digits: 1797 images of 8 x 8 pixels). Both made by tools/make_data.py.
*/

/* check helpers: py('python condition', 'python expression shown under "We found" when it fails') */
const py = (cond, found) => c => c.check(cond, found);
const drew = c => c.ok(c.figs > 0, c.figs ? '' : 'no chart was drawn');

/* The starter is the solution's numbered comments (column 0) and its imports, with room to write. */
const todo = s => s.split('\n').filter(l => /^#|^(import|from) /.test(l))
  .map((l, i, a) => l.startsWith('#') ? (i && !a[i - 1].startsWith('#') ? '\n' : '') + l + '\n\n' : l).join('\n').replace(/\n+$/, '\n');

/* ---------------------------------------------------------------- given blocks */
const G_LOAD = String.raw`import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---- given: the wines (Activity 1) ----
df = pd.read_csv("wine.csv")
X = df.drop(columns="cultivar")    # 13 measurements
y = df["cultivar"]                 # 1, 2 or 3
`;

const G_SCALE = String.raw`
# ---- given: standardised measurements (Activity 2) ----
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_s = scaler.fit_transform(X)
`;

const G_EIG = String.raw`
# ---- given: covariance matrix and sorted eigenvectors (Activity 3) ----
C = np.cov(X_s, rowvar=False)
eigvals, eigvecs = np.linalg.eigh(C)
order = np.argsort(eigvals)[::-1]
eigvals, eigvecs = eigvals[order], eigvecs[:, order]
`;

const G_PCA2 = String.raw`
# ---- given: a two-component PCA (Activity 4) ----
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
Z = pca.fit_transform(X_s)
`;

const G_DIGITS = String.raw`import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---- given: the handwritten digits ----
digits = pd.read_csv("digits.csv")
D = digits.drop(columns="digit").values    # 1797 images x 64 pixels (0 = white, 16 = black)
labels = digits["digit"].values            # 0 to 9
`;

const YOURS = '\n# ---- your code ----\n';

/* ---------------------------------------------------------------- student parts (proper code) */
const A1 = String.raw`import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Read wine.csv into df. Print df.shape and df.head()
df = pd.read_csv("wine.csv")
print(df.shape)
print(df.head())

# 2. X = the 13 measurements (every column except cultivar); y = the cultivar column
X = df.drop(columns="cultivar")
y = df["cultivar"]

# 3. counts = how many wines of each cultivar (sorted by cultivar)
counts = y.value_counts().sort_index()
print(counts)

# 4. corr = the correlation matrix of X; partner = the measurement most correlated with flavanoids
corr = X.corr()
partner = corr["flavanoids"].drop("flavanoids").abs().idxmax()
print("flavanoids moves with", partner, round(corr.loc["flavanoids", partner], 2))

# 5. n_strong = how many pairs of measurements have |r| > 0.6 (count each pair once)
n_strong = int(np.triu(np.abs(corr.values) > 0.6, k=1).sum())
print("strongly correlated pairs:", n_strong)

# 6. Draw the correlation matrix as a heatmap
plt.figure(figsize=(7, 6))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="r")
plt.xticks(range(13), X.columns, rotation=90)
plt.yticks(range(13), X.columns)
plt.title("Correlation between the 13 measurements")
plt.tight_layout()
plt.show()
`;

const A2 = String.raw`from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 1. variances = the variance of each column of X, from smallest to largest
variances = X.var().sort_values()
print(variances.round(3))

# 2. biggest = the column with the largest variance; spread = largest variance / smallest variance
biggest = variances.idxmax()
spread = variances.max() / variances.min()
print(biggest, "has", round(spread), "times the variance of the smallest column")

# 3. Standardise: scaler = StandardScaler(), X_s = scaler.fit_transform(X)
scaler = StandardScaler()
X_s = scaler.fit_transform(X)
print("means:", X_s.mean(axis=0).round(2))
print("std:  ", X_s.std(axis=0).round(2))

# 4. Share of the variance on the first component, without and with scaling
raw_pc1 = PCA().fit(X).explained_variance_ratio_[0]
scaled_pc1 = PCA().fit(X_s).explained_variance_ratio_[0]
print("PC1 share   raw: %.3f   standardised: %.3f" % (raw_pc1, scaled_pc1))

# 5. Bar chart of the variances on a log scale
plt.figure(figsize=(7, 5))
plt.barh(variances.index, variances.values)
plt.xscale("log")
plt.xlabel("variance (log scale)")
plt.title("The columns live on very different scales")
plt.tight_layout()
plt.show()
`;

const A3 = String.raw`# 1. C = the covariance matrix of the 13 standardised columns (13 x 13)
C = np.cov(X_s, rowvar=False)
print(C.shape)
print(C[:3, :3].round(2))

# 2. eigvals, eigvecs = np.linalg.eigh(C)
eigvals, eigvecs = np.linalg.eigh(C)

# 3. Sort from the largest eigenvalue to the smallest (sort the columns of eigvecs the same way)
order = np.argsort(eigvals)[::-1]
eigvals = eigvals[order]
eigvecs = eigvecs[:, order]
print(eigvals.round(2))

# 4. ratio = each eigenvalue's share of the total variance; n_kaiser = how many eigenvalues are above 1
ratio = eigvals / eigvals.sum()
n_kaiser = int((eigvals > 1).sum())
print("first three shares:", ratio[:3].round(3), " eigenvalues above 1:", n_kaiser)

# 5. pc1 = the first eigenvector as a Series labelled by measurement; check C @ v = lambda * v
pc1 = pd.Series(eigvecs[:, 0], index=X.columns)
print(pc1.round(2))
print("C @ v == lambda v:", np.allclose(C @ eigvecs[:, 0], eigvals[0] * eigvecs[:, 0]))

# 6. Bar chart of the eigenvalues with a line at 1
plt.figure(figsize=(7, 4))
plt.bar(range(1, 14), eigvals)
plt.axhline(1, color="red", linestyle="--", label="eigenvalue = 1")
plt.xlabel("component")
plt.ylabel("eigenvalue (variance)")
plt.legend()
plt.show()
`;

const A4 = String.raw`from sklearn.decomposition import PCA

# 1. W = the first two eigenvectors (13 x 2); scores = X_s projected onto them (178 x 2)
W = eigvecs[:, :2]
scores = X_s @ W
print(scores.shape)
print(scores[:3].round(3))

# 2. The same with scikit-learn: pca = PCA(n_components=2), Z = pca.fit_transform(X_s)
pca = PCA(n_components=2)
Z = pca.fit_transform(X_s)
print(Z[:3].round(3))

# 3. signs = +1 or -1 per component; match = True when scores * signs equals Z
signs = np.sign((scores * Z).sum(axis=0))
match = np.allclose(scores * signs, Z)
print("signs:", signs, " match:", match)

# 4. var_pc1 = the variance of the first column of scores (ddof=1); compare with eigvals[0]
var_pc1 = scores[:, 0].var(ddof=1)
print(round(var_pc1, 4), round(eigvals[0], 4), round(pca.explained_variance_[0], 4))

# 5. Scatter plot of scores, coloured by cultivar
plt.figure(figsize=(6, 5))
plt.scatter(scores[:, 0], scores[:, 1], c=y, cmap="viridis", alpha=0.8)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("178 wines projected by hand")
plt.show()
`;

const A5 = String.raw`# 1. pca_all = PCA() fitted on X_s (it keeps all 13 components)
pca_all = PCA().fit(X_s)

# 2. evr = the explained variance ratio of each component; cum = the running total
evr = pca_all.explained_variance_ratio_
cum = np.cumsum(evr)
print(evr.round(3))
print(cum.round(3))

# 3. n_90 = the smallest number of components that keeps at least 90% of the variance
n_90 = int(np.argmax(cum >= 0.90)) + 1
print("components for 90%:", n_90)

# 4. pca90 = PCA(n_components=0.90) fitted on X_s: scikit-learn picks the number for you
pca90 = PCA(n_components=0.90).fit(X_s)
print("scikit-learn chose", pca90.n_components_)

# 5. X_90 = X_s reduced with pca90
X_90 = pca90.transform(X_s)
print(X_s.shape, "->", X_90.shape)

# 6. Scree plot: bars for evr, a line for cum, a dashed line at 0.90
plt.figure(figsize=(7, 4))
plt.bar(range(1, 14), evr, label="each component")
plt.plot(range(1, 14), cum, marker="o", color="orange", label="cumulative")
plt.axhline(0.90, color="red", linestyle="--")
plt.xlabel("component")
plt.ylabel("share of variance")
plt.legend()
plt.show()
`;

const A6 = String.raw`# 1. pcs = a DataFrame of Z with columns PC1 and PC2, plus a cultivar column
pcs = pd.DataFrame(Z, columns=["PC1", "PC2"])
pcs["cultivar"] = y.values
print(pcs.head())

# 2. centroids = the mean PC1 and PC2 of each cultivar
centroids = pcs.groupby("cultivar").mean()
print(centroids.round(2))

# 3. kept = the share of the variance the two components keep
kept = pca.explained_variance_ratio_.sum()
print("two components keep %.1f%% of the variance" % (100 * kept))

# 4. A new wine arrives: scale it with the same scaler, project it with the same pca
new_wine = pd.DataFrame([[13.2, 3.3, 2.4, 21.0, 100, 1.7, 0.8, 0.45, 1.2, 7.5, 0.7, 1.7, 630]], columns=X.columns)
new_point = pca.transform(scaler.transform(new_wine))
distances = np.linalg.norm(centroids.values - new_point, axis=1)
guess = centroids.index[np.argmin(distances)]
print("new wine at", new_point.round(2), "-> closest to cultivar", guess)

# 5. Scatter plot: one colour per cultivar, the centroids, the new wine, and axis labels with the shares
plt.figure(figsize=(7, 5))
for c in [1, 2, 3]:
    part = pcs[pcs["cultivar"] == c]
    plt.scatter(part["PC1"], part["PC2"], alpha=0.7, label="cultivar %d" % c)
plt.scatter(centroids["PC1"], centroids["PC2"], marker="X", s=150, c="black", label="centroids")
plt.scatter(new_point[0, 0], new_point[0, 1], marker="*", s=300, c="red", label="new wine")
plt.xlabel("PC1 (%.1f%%)" % (100 * pca.explained_variance_ratio_[0]))
plt.ylabel("PC2 (%.1f%%)" % (100 * pca.explained_variance_ratio_[1]))
plt.legend()
plt.show()
`;

const A7 = String.raw`# 1. loadings = a 13 x 2 table of pca.components_ (transposed), rows = measurements, columns PC1, PC2
loadings = pd.DataFrame(pca.components_.T, index=X.columns, columns=["PC1", "PC2"])
print(loadings.round(2))

# 2. top5_pc1 = the 5 measurements with the largest |loading| on PC1, largest first (a list of names)
top5_pc1 = loadings["PC1"].abs().sort_values(ascending=False).index[:5].tolist()
print("PC1 is mostly:", top5_pc1)

# 3. top_pc2 = the measurement with the largest |loading| on PC2
top_pc2 = loadings["PC2"].abs().idxmax()
print("PC2 is mostly:", top_pc2)

# 4. norms = the length of each component (one per row of components_); dot = PC1 . PC2
norms = np.linalg.norm(pca.components_, axis=1)
dot = pca.components_[0] @ pca.components_[1]
print("lengths:", norms.round(3), " dot product:", round(dot, 6))

# 5. Biplot: the wines as points and each measurement as an arrow
plt.figure(figsize=(7, 6))
plt.scatter(Z[:, 0], Z[:, 1], c=y, cmap="viridis", alpha=0.35)
for name, (a, b) in loadings.iterrows():
    plt.arrow(0, 0, 4 * a, 4 * b, color="red", head_width=0.08)
    plt.text(4.3 * a, 4.3 * b, name, fontsize=8)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Biplot: which measurements build each component")
plt.show()
`;

const A8 = String.raw`from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

# 1. Split: 30% test, stratified by y, random_state=42
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

# 2. model = StandardScaler -> PCA(2) -> LogisticRegression(max_iter=1000), trained on the training set
model = make_pipeline(StandardScaler(), PCA(n_components=2), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
acc_pca2 = model.score(X_test, y_test)

# 3. full = StandardScaler -> LogisticRegression on all 13 measurements
full = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
full.fit(X_train, y_train)
acc_full = full.score(X_test, y_test)

# 4. no_scale = PCA(2) -> LogisticRegression, without the scaler
no_scale = make_pipeline(PCA(n_components=2), LogisticRegression(max_iter=1000))
no_scale.fit(X_train, y_train)
acc_no_scale = no_scale.score(X_test, y_test)
print("2 PCs: %.3f   all 13: %.3f   2 PCs unscaled: %.3f" % (acc_pca2, acc_full, acc_no_scale))

# 5. Bar chart of the three test accuracies
plt.figure(figsize=(6, 4))
plt.bar(["scaled + PCA(2)", "all 13", "PCA(2), no scaling"], [acc_pca2, acc_full, acc_no_scale])
plt.ylim(0, 1)
plt.ylabel("test accuracy")
plt.show()
`;

const A9 = String.raw`from sklearn.decomposition import PCA

# 1. pca20 = PCA(n_components=20) fitted on D; codes = D transformed (1797 x 20)
pca20 = PCA(n_components=20).fit(D)
codes = pca20.transform(D)
print(D.shape, "->", codes.shape)

# 2. D_back = codes turned back into 64 pixels; err20 = mean squared error per pixel; kept20 = variance kept
D_back = pca20.inverse_transform(codes)
err20 = np.mean((D - D_back) ** 2)
kept20 = pca20.explained_variance_ratio_.sum()
print("error per pixel: %.2f   variance kept: %.3f" % (err20, kept20))

# 3. ratio = how many times smaller each image is stored (64 numbers -> 20)
ratio = D.shape[1] / codes.shape[1]
print("compression:", ratio)

# 4. errors = the reconstruction error for each k in ks
ks = [2, 5, 10, 20, 30, 40]
errors = []
for k in ks:
    p = PCA(n_components=k).fit(D)
    errors.append(np.mean((D - p.inverse_transform(p.transform(D))) ** 2))
print([round(e, 2) for e in errors])

# 5. n_for_90 = the number of components that keeps 90% of the variance
n_for_90 = PCA(n_components=0.90).fit(D).n_components_
print("components for 90%:", n_for_90)

# 6. Show 6 digits: originals on the top row, reconstructions from 20 numbers below
fig, axes = plt.subplots(2, 6, figsize=(9, 3.2))
for i in range(6):
    axes[0, i].imshow(D[i].reshape(8, 8), cmap="gray_r")
    axes[1, i].imshow(D_back[i].reshape(8, 8), cmap="gray_r")
    axes[0, i].axis("off")
    axes[1, i].axis("off")
axes[0, 0].set_title("original", loc="left")
axes[1, 0].set_title("from 20 numbers", loc="left")
plt.show()
`;

const A10 = String.raw`from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier

# 1. Split: 25% test, stratified by labels, random_state=42
D_train, D_test, l_train, l_test = train_test_split(D, labels, test_size=0.25, stratify=labels, random_state=42)

# 2. pipe = PCA -> KNeighborsClassifier; grid tries 2, 5, 10, 20, 30, 40 components with 5-fold cross-validation
pipe = make_pipeline(PCA(random_state=42), KNeighborsClassifier())
grid = GridSearchCV(pipe, {"pca__n_components": [2, 5, 10, 20, 30, 40]}, cv=5)
grid.fit(D_train, l_train)

# 3. best_k = the best number of components; cv_scores = the mean cross-validation accuracy of each
best_k = grid.best_params_["pca__n_components"]
cv_scores = grid.cv_results_["mean_test_score"]
print("best k:", best_k, " cv accuracy:", cv_scores.round(3))

# 4. test_acc = the tuned model on the test set; acc_raw = KNN on all 64 pixels
test_acc = grid.score(D_test, l_test)
acc_raw = KNeighborsClassifier().fit(D_train, l_train).score(D_test, l_test)
print("test accuracy with %d components: %.3f   with all 64 pixels: %.3f" % (best_k, test_acc, acc_raw))

# 5. Line chart of cv_scores against the number of components
plt.figure(figsize=(6, 4))
plt.plot([2, 5, 10, 20, 30, 40], cv_scores, marker="o")
plt.xlabel("number of components")
plt.ylabel("cross-validation accuracy")
plt.title("How many components does KNN need?")
plt.show()
`;

/* ================================================================== activities */
const ACTIVITIES = [

/* ================================================================== 1 */
{
  id: 1, module: 'Why PCA', topic: 'Correlated features', edit: 'py', art: 'img/act1.png',
  data: ['wine.csv'],
  title: 'Thirteen Measurements, One Story',
  story: 'The **Ridgeview Wine Lab** tests every wine that comes in: alcohol, acids, phenols, colour, and nine more, **13 numbers per wine**. The 178 wines in the file come from three grape cultivars. Thirteen numbers are hard to look at, and many of them say almost the same thing: wines rich in one phenol are rich in the others. **Principal component analysis (PCA)** turns many correlated columns into a few new ones that keep most of the information. First, see how much the columns overlap.',
  steps: [
    { text: 'Read the file and print its shape and first rows.', code: 'df = pd.read_csv("wine.csv")' },
    'Make `X` = every column except `cultivar` (13 columns) with `df.drop(columns="cultivar")`, and `y = df["cultivar"]`.',
    'Make `counts`: how many wines of each cultivar, with `y.value_counts().sort_index()`.',
    { text: 'Make `corr = X.corr()`. Find `partner`: the measurement most strongly correlated with `flavanoids` (by size, ignoring the sign, and not flavanoids itself):', code: 'partner = corr["flavanoids"].drop("flavanoids").abs().idxmax()' },
    { text: 'Count `n_strong`: the pairs of measurements with |r| above 0.6, each pair once. `np.triu(…, k=1)` keeps only the part above the diagonal:', code: 'n_strong = int(np.triu(np.abs(corr.values) > 0.6, k=1).sum())' },
    'Draw `corr` as a heatmap with `plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)`, a colour bar, and the column names on both axes.'
  ],
  practise: ['read_csv', 'drop', 'value_counts', 'corr', 'np.triu', 'imshow'],
  starter: { py: todo(A1) },
  solution: { py: A1 },
  checks: [
    { text: '`df` has 178 rows and 14 columns', pts: 1,
      test: py('df.shape == (178, 14)', '"df.shape = %s" % (df.shape,)'),
      explain: 'Each row is one wine: 13 measurements and the cultivar (the grape variety, 1 to 3).',
      fix: 'df = pd.read_csv("wine.csv")' },
    { text: '`X` holds the 13 measurements (no cultivar) and `y` the 178 cultivars', pts: 2,
      test: py('X.shape == (178, 13) and "cultivar" not in X.columns and len(y) == 178 and set(y) == {1, 2, 3}', '"X.shape = %s, columns include cultivar: %s, len(y) = %d" % (X.shape, "cultivar" in X.columns, len(y))'),
      explain: 'PCA only looks at the inputs. The cultivar is the answer we will try to see in the picture later, so it must **not** be one of the columns PCA mixes.',
      fix: 'X = df.drop(columns="cultivar")\ny = df["cultivar"]' },
    { text: '`counts` gives 59, 71 and 48 wines for cultivars 1, 2, 3', pts: 1,
      test: py('list(counts.index) == [1, 2, 3] and list(counts.values) == [59, 71, 48]', '"counts = %s" % (dict(counts),)'),
      explain: '`value_counts()` counts each value; `sort_index()` puts them in cultivar order. The classes are a little unbalanced, which matters later when we split.',
      fix: 'counts = y.value_counts().sort_index()' },
    { text: '`corr` is the 13 × 13 correlation matrix of X', pts: 1,
      test: py('L.np.shape(corr) == (13, 13) and L.np.allclose(L.np.asarray(corr), L.WX().corr().values)', '"corr has shape %s" % (L.np.shape(corr),)'),
      explain: 'The correlation r of two columns is between −1 and 1. Values near ±1 mean the two columns move together, so one of them adds little new information.',
      fix: 'corr = X.corr()' },
    { text: '`partner` is the measurement most correlated with flavanoids', pts: 2,
      test: py('partner == L.WX().corr()["flavanoids"].drop("flavanoids").abs().idxmax()', '"partner = %r" % (partner,)'),
      explain: 'Drop flavanoids itself first: every column has r = 1 with itself. Take `.abs()` so a strong **negative** correlation counts as strong too. Flavanoids and total phenols have r ≈ 0.86: they carry almost the same information.',
      fix: 'partner = corr["flavanoids"].drop("flavanoids").abs().idxmax()' },
    { text: '`n_strong` counts each strongly correlated pair once', pts: 1,
      test: py('n_strong == int(L.np.triu(L.np.abs(L.WX().corr().values) > 0.6, k=1).sum())', '"n_strong = %r" % (n_strong,)'),
      explain: 'The matrix is symmetric (r of a with b = r of b with a) and its diagonal is all 1. `np.triu(…, k=1)` keeps only the cells above the diagonal, so each pair is counted once. Many strong pairs is exactly the situation where PCA helps.',
      fix: 'n_strong = int(np.triu(np.abs(corr.values) > 0.6, k=1).sum())' },
    { text: 'The heatmap is drawn', pts: 1, test: drew,
      explain: 'A heatmap of the correlation matrix shows blocks of columns that move together: those blocks will become principal components.',
      fix: 'plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)\nplt.colorbar()\nplt.show()' }
  ],
  quiz: [
    { q: 'Two columns have a correlation of −0.92. What does that tell you?',
      options: ['They are unrelated', 'When one goes up the other goes down, almost in a straight line: they carry nearly the same information', 'One of them has missing values', 'They must be measured in the same units'],
      answer: 1, explain: 'A strong negative correlation is as strong as a positive one; only the direction differs. Knowing one column, you can nearly predict the other.' },
    { q: 'Why is `cultivar` left out of X before PCA?',
      options: ['PCA cannot read integers', 'It is the label we want to explain; PCA is unsupervised and should only see the inputs', 'It has the largest variance', 'It would make the matrix too big'],
      answer: 1, explain: 'PCA never uses labels. Keeping the label out lets us check afterwards whether the components separate the cultivars on their own.' }
  ]
},

/* ================================================================== 2 */
{
  id: 2, module: 'Why PCA', topic: 'Standardising before PCA', edit: 'py', art: 'img/act2.png',
  title: 'Put Every Measurement on the Same Scale',
  story: 'PCA looks for the directions where the data **varies the most**. That is a problem when the columns use different units: proline is measured in the hundreds and thousands, hue in tenths. Without care, PCA would decide that proline **is** the wine. **Standardising** (subtract the mean, divide by the standard deviation) gives every column mean 0 and standard deviation 1, so each one gets a fair vote.',
  steps: [
    'Make `variances = X.var().sort_values()` and print it.',
    'Make `biggest` = the name of the column with the largest variance (`idxmax`), and `spread` = the largest variance divided by the smallest.',
    'Make `scaler = StandardScaler()` and `X_s = scaler.fit_transform(X)`. Print the column means and standard deviations of `X_s`, rounded.',
    { text: 'Compare the share of variance on the first component, on the raw and on the standardised data:', code: 'raw_pc1 = PCA().fit(X).explained_variance_ratio_[0]\nscaled_pc1 = PCA().fit(X_s).explained_variance_ratio_[0]' },
    'Draw `variances` as a horizontal bar chart (`plt.barh`) with a log x-axis (`plt.xscale("log")`).'
  ],
  practise: ['var', 'idxmax', 'StandardScaler', 'fit_transform', 'explained_variance_ratio_'],
  starter: { py: G_LOAD + YOURS + todo(A2) },
  solution: { py: G_LOAD + YOURS + A2 },
  checks: [
    { text: '`variances` holds the 13 column variances, smallest first', pts: 1,
      test: py('len(variances) == 13 and L.np.allclose(variances.values, L.WX().var().sort_values().values) and list(variances.index) == list(L.WX().var().sort_values().index)', '"first three: %s" % (dict(variances.iloc[:3].round(3)),)'),
      explain: '`X.var()` gives one variance per column (with ddof = 1, as statistics books do). Sorting makes the gap obvious: from about 0.015 to about 99,000.',
      fix: 'variances = X.var().sort_values()' },
    { text: '`biggest` is proline and `spread` is the largest over the smallest variance', pts: 1,
      test: py('biggest == L.WX().var().idxmax() and abs(spread - L.WX().var().max() / L.WX().var().min()) < 1e-6 * spread', '"biggest = %r, spread = %.1f" % (biggest, spread)'),
      explain: 'Proline\'s variance is millions of times larger than the smallest column\'s. That is a fact about **units**, not about importance.',
      fix: 'biggest = variances.idxmax()\nspread = variances.max() / variances.min()' },
    { text: '`X_s` is X standardised: every column has mean 0 and standard deviation 1', pts: 2,
      test: py('L.np.shape(X_s) == (178, 13) and L.np.allclose(X_s, L.Xs())', '"X_s column std: %s" % (L.np.round(L.np.std(X_s, axis=0)[:4], 3).tolist(),)'),
      explain: '`StandardScaler` computes z = (x − mean) / std for every column. After it, a change of 1 means "one standard deviation" in every column, so the units no longer matter. A MinMaxScaler would squeeze the values into 0–1 instead, but leaves different spreads.',
      fix: 'scaler = StandardScaler()\nX_s = scaler.fit_transform(X)' },
    { text: '`scaler` was fitted on X (it knows the 13 means)', pts: 1,
      test: py('L.np.allclose(scaler.mean_, L.WX().mean().values)', '"scaler.mean_ = %s" % (L.np.round(getattr(scaler, "mean_", L.np.array([])), 2)[:4].tolist(),)'),
      explain: 'The fitted scaler remembers the means and standard deviations. Later we use the **same** scaler to transform new wines.',
      fix: 'scaler = StandardScaler()\nX_s = scaler.fit_transform(X)' },
    { text: '`raw_pc1` is the first component\'s share on the raw data (almost all of it)', pts: 1,
      test: py('abs(raw_pc1 - L.PCA().fit(L.WX()).explained_variance_ratio_[0]) < 1e-6', '"raw_pc1 = %.4f" % raw_pc1'),
      explain: 'On raw data PC1 keeps about 99.8% of the variance. That sounds great but it is a trap: PC1 is simply the proline column. PCA found the biggest **number**, not the biggest pattern.',
      fix: 'raw_pc1 = PCA().fit(X).explained_variance_ratio_[0]' },
    { text: '`scaled_pc1` is the first component\'s share on the standardised data', pts: 1,
      test: py('abs(scaled_pc1 - L.PCA().fit(L.Xs()).explained_variance_ratio_[0]) < 1e-6', '"scaled_pc1 = %.4f" % scaled_pc1'),
      explain: 'After standardising, PC1 keeps about 36%: an honest share, built from many columns that move together. Standardise whenever the columns have different units.',
      fix: 'scaled_pc1 = PCA().fit(X_s).explained_variance_ratio_[0]' },
    { text: 'The bar chart of variances is drawn', pts: 1, test: drew,
      explain: 'A log axis lets values from 0.01 to 100,000 share one chart.',
      fix: 'plt.barh(variances.index, variances.values)\nplt.xscale("log")\nplt.show()' }
  ],
  quiz: [
    { q: 'You run PCA on house data with price (in dollars) and number of bedrooms, without scaling. What will PC1 be?',
      options: ['Bedrooms, because it is a count', 'Almost exactly the price column, because its variance is enormous', 'An equal mix of both', 'PCA refuses to run'],
      answer: 1, explain: 'PCA maximises variance, and variance depends on units. Dollars vary by hundreds of thousands, bedrooms by a few.' },
    { q: 'When might you **not** standardise before PCA?',
      options: ['Never: always standardise', 'When every column is in the same unit and its size matters, such as pixel brightness', 'When there are more than 10 columns', 'When the data has a label'],
      answer: 1, explain: 'Pixels (Activity 9) share one scale from 0 to 16; a pixel that barely changes should count less. Scaling it up would amplify noise.' }
  ]
},

/* ================================================================== 3 */
{
  id: 3, module: 'PCA by hand', topic: 'Covariance and eigenvectors', edit: 'py', art: 'img/act3.png',
  title: 'Find the Directions of Most Variance',
  story: 'Under the hood, PCA is linear algebra. The **covariance matrix** C says how every pair of columns varies together. Its **eigenvectors** are the principal directions: arrows in 13-dimensional space along which the wines spread out. Each **eigenvalue** is the variance along its arrow. Sort the arrows from the largest eigenvalue down and you have the principal components, in order of importance.',
  steps: [
    'Make `C = np.cov(X_s, rowvar=False)`: `rowvar=False` says the columns are the variables, so C is 13 × 13.',
    'Make `eigvals, eigvecs = np.linalg.eigh(C)`. `eigh` is for symmetric matrices; each **column** `eigvecs[:, k]` is one eigenvector.',
    { text: '`eigh` returns the eigenvalues from smallest to largest. Reverse them, and reorder the **columns** of `eigvecs` the same way:', code: 'order = np.argsort(eigvals)[::-1]\neigvals = eigvals[order]\neigvecs = eigvecs[:, order]' },
    'Make `ratio = eigvals / eigvals.sum()` and `n_kaiser` = how many eigenvalues are above 1 (as an int).',
    'Make `pc1 = pd.Series(eigvecs[:, 0], index=X.columns)` and print it. Check that `C @ v` equals `λ v` with `np.allclose`.',
    'Draw the eigenvalues as a bar chart with a dashed line at 1.'
  ],
  practise: ['np.cov', 'np.linalg.eigh', 'argsort', 'eigenvalues', 'eigenvectors'],
  starter: { py: G_LOAD + G_SCALE + YOURS + todo(A3) },
  solution: { py: G_LOAD + G_SCALE + YOURS + A3 },
  checks: [
    { text: '`C` is the 13 × 13 covariance matrix of the columns of X_s', pts: 2,
      test: py('L.np.shape(C) == (13, 13) and L.np.allclose(C, L.np.cov(L.Xs(), rowvar=False))', '"C has shape %s" % (L.np.shape(C),)'),
      explain: 'By default `np.cov` treats each **row** as a variable, which would give a 178 × 178 matrix of wines. `rowvar=False` makes the columns the variables. On standardised data the diagonal is about 1 (each column\'s variance) and the rest is the correlation matrix.',
      fix: 'C = np.cov(X_s, rowvar=False)' },
    { text: '`eigvals` are the 13 eigenvalues, largest first', pts: 2,
      test: py('L.np.shape(eigvals) == (13,) and L.np.allclose(eigvals, L.eig()[0])', '"eigvals = %s" % (L.np.round(eigvals, 2).tolist(),)'),
      explain: '`np.linalg.eigh` returns them in **ascending** order; PCA wants the biggest first. `np.argsort(eigvals)[::-1]` gives the positions from largest to smallest.',
      fix: 'order = np.argsort(eigvals)[::-1]\neigvals = eigvals[order]' },
    { text: 'Each column of `eigvecs` is the eigenvector of the matching eigenvalue', pts: 2,
      test: py('L.np.shape(eigvecs) == (13, 13) and L.same_cols(eigvecs, L.eig()[1])', '"first column is an eigenvector of the largest eigenvalue: %s" % L.same_cols(L.np.asarray(eigvecs)[:, 0], L.eig()[1][:, 0])'),
      explain: 'The eigenvectors are the **columns**. Reorder them with `eigvecs[:, order]`; `eigvecs[order]` shuffles the rows instead and breaks every pair. A correct pair satisfies C v = λ v.',
      fix: 'eigvecs = eigvecs[:, order]' },
    { text: '`ratio` is each eigenvalue\'s share of the total, and `n_kaiser` counts eigenvalues above 1', pts: 1,
      test: py('L.np.allclose(ratio, L.eig()[0] / L.eig()[0].sum()) and n_kaiser == int((L.eig()[0] > 1).sum())', '"ratio[:3] = %s, n_kaiser = %r" % (L.np.round(ratio, 3)[:3].tolist(), n_kaiser)'),
      explain: 'The eigenvalues add up to the total variance (13 columns of variance about 1), so each one divided by the sum is the share it explains: about 36%, 19%, 11%. The **Kaiser rule** keeps components with an eigenvalue above 1, i.e. worth more than one original column.',
      fix: 'ratio = eigvals / eigvals.sum()\nn_kaiser = int((eigvals > 1).sum())' },
    { text: '`pc1` is the first eigenvector, labelled by measurement', pts: 1,
      test: py('isinstance(pc1, L.pd.Series) and list(pc1.index) == list(L.WX().columns) and L.same_cols(pc1.values, L.eig()[1][:, 0])', '"pc1 = %s" % (pc1.round(2).to_dict() if hasattr(pc1, "round") else pc1,)'),
      explain: 'The 13 numbers are the **weights** of PC1: a wine\'s PC1 score is the weighted sum of its standardised measurements. The sign of a whole eigenvector is arbitrary: v and −v are equally valid.',
      fix: 'pc1 = pd.Series(eigvecs[:, 0], index=X.columns)' },
    { text: 'The eigenvalue chart is drawn', pts: 1, test: drew,
      explain: 'This bar chart is the "scree plot" in its raw form: a few tall bars, then a long flat tail of small ones.',
      fix: 'plt.bar(range(1, 14), eigvals)\nplt.axhline(1, color="red", linestyle="--")\nplt.show()' }
  ],
  quiz: [
    { q: 'What does the largest eigenvalue of the covariance matrix measure?',
      options: ['The number of components to keep', 'The variance of the data along the first principal direction', 'The correlation between PC1 and PC2', 'The mean of the data'],
      answer: 1, explain: 'Each eigenvalue is the variance of the data projected onto its eigenvector. The largest one belongs to the direction of most spread.' },
    { q: 'Why can a library return −v instead of v for an eigenvector?',
      options: ['It is a bug', 'Both point along the same line, so both are valid eigenvectors; the sign carries no meaning', 'Negative vectors explain more variance', 'Because the data was standardised'],
      answer: 1, explain: 'C(−v) = λ(−v). Flipping a component\'s sign mirrors the picture but changes nothing else.' }
  ]
},

/* ================================================================== 4 */
{
  id: 4, module: 'PCA by hand', topic: 'Projection, and checking with scikit-learn', edit: 'py', art: 'img/act4.png',
  title: 'Project the Wines, Then Let scikit-learn Do It',
  story: 'With the directions found, each wine gets new coordinates: its **scores**, computed by projecting its standardised measurements onto the top eigenvectors. Keeping two components turns 13 numbers into 2. Then you will see that scikit-learn\'s `PCA` gives the same answer (perhaps with a flipped sign), so from now on you can use it with confidence.',
  steps: [
    'Make `W = eigvecs[:, :2]` (the first two eigenvectors, 13 × 2) and `scores = X_s @ W` (178 × 2).',
    'Make `pca = PCA(n_components=2)` and `Z = pca.fit_transform(X_s)`.',
    { text: 'Compare: `signs` holds +1 or −1 per component, and `match` is True when the two agree after flipping:', code: 'signs = np.sign((scores * Z).sum(axis=0))\nmatch = np.allclose(scores * signs, Z)' },
    'Make `var_pc1 = scores[:, 0].var(ddof=1)` and print it beside `eigvals[0]` and `pca.explained_variance_[0]`.',
    'Draw `scores` as a scatter plot coloured by `y`, with axis labels.'
  ],
  practise: ['matrix product @', 'PCA', 'fit_transform', 'explained_variance_', 'sign of a component'],
  starter: { py: G_LOAD + G_SCALE + G_EIG + YOURS + todo(A4) },
  solution: { py: G_LOAD + G_SCALE + G_EIG + YOURS + A4 },
  checks: [
    { text: '`W` holds the first two eigenvectors as columns (13 × 2)', pts: 1,
      test: py('L.np.shape(W) == (13, 2) and L.same_cols(W, L.eig()[1][:, :2])', '"W has shape %s" % (L.np.shape(W),)'),
      explain: 'The eigenvectors are the **columns** of eigvecs, so the first two are `eigvecs[:, :2]`. `eigvecs[:2]` would take the first two **rows**: two numbers from every eigenvector.',
      fix: 'W = eigvecs[:, :2]' },
    { text: '`scores` are the standardised wines projected onto W (178 × 2)', pts: 2,
      test: py('L.np.shape(scores) == (178, 2) and L.same_cols(scores, L.Xs() @ L.eig()[1][:, :2], 1e-6)', '"scores has shape %s, first row %s" % (L.np.shape(scores), L.np.round(L.np.asarray(scores)[0], 3).tolist())'),
      explain: 'Projection is a matrix product: each wine\'s 13 standardised values times each eigenvector\'s 13 weights. Use `X_s`, not `X`: the directions were found on standardised data.',
      fix: 'scores = X_s @ W' },
    { text: '`pca` keeps 2 components and `Z` is its output on X_s', pts: 2,
      test: py('L.fitted(pca) and pca.n_components_ == 2 and L.np.allclose(pca.mean_, 0, atol=1e-9) and L.same_cols(Z, L.Xs() @ L.eig()[1][:, :2], 1e-6)', '"n_components_ = %s, Z shape %s" % (getattr(pca, "n_components_", None), L.np.shape(Z))'),
      explain: '`PCA(n_components=2).fit_transform(X_s)` finds the directions and projects in one step. It centres the data itself; on X_s the means are already 0.',
      fix: 'pca = PCA(n_components=2)\nZ = pca.fit_transform(X_s)' },
    { text: '`match` is True: your scores equal scikit-learn\'s up to sign', pts: 1,
      test: py('bool(match) is True and L.np.shape(signs) == (2,)', '"match = %r, signs = %s" % (match, L.np.asarray(signs).tolist())'),
      explain: 'Each component may come out flipped, because v and −v are both valid. Multiplying by the sign of the dot product lines them up. When they match, you know what `PCA` does inside.',
      fix: 'signs = np.sign((scores * Z).sum(axis=0))\nmatch = np.allclose(scores * signs, Z)' },
    { text: '`var_pc1` (the variance of the PC1 scores) equals the first eigenvalue', pts: 1,
      test: py('abs(var_pc1 - L.eig()[0][0]) < 1e-9', '"var_pc1 = %.6f, eigvals[0] = %.6f" % (var_pc1, L.eig()[0][0])'),
      explain: 'This is what an eigenvalue **means**: the variance of the data along its direction. `ddof=1` matches `np.cov` and scikit-learn\'s `explained_variance_`.',
      fix: 'var_pc1 = scores[:, 0].var(ddof=1)' },
    { text: 'The scatter plot is drawn', pts: 1, test: drew,
      explain: 'Coloured by cultivar, the three groups already fall in different places, though PCA never saw the labels.',
      fix: 'plt.scatter(scores[:, 0], scores[:, 1], c=y)\nplt.show()' }
  ],
  quiz: [
    { q: 'X_s is 178 × 13 and W is 13 × 2. What is the shape of `X_s @ W`?',
      options: ['13 × 2', '178 × 13', '178 × 2', '2 × 178'],
      answer: 2, explain: 'The inner sizes (13) cancel: one row per wine, one column per component.' },
    { q: 'Your PC1 scores are the exact negatives of a classmate\'s. Who is wrong?',
      options: ['You', 'Your classmate', 'Neither: the sign of a component is arbitrary', 'Both: scores cannot be negative'],
      answer: 2, explain: 'Flipping a component mirrors the plot along that axis. Distances, variances and the separation of the groups are unchanged.' }
  ]
},

/* ================================================================== 5 */
{
  id: 5, module: 'PCA with scikit-learn', topic: 'Explained variance and the scree plot', edit: 'py', art: 'img/act5.png',
  title: 'How Many Components Are Enough?',
  story: 'The lab manager asks: "If we keep fewer numbers per wine, how much do we lose?" The **explained variance ratio** answers it: each component\'s share of the total variance. Its running total tells you how many components you need to keep, say, 90% of the information. A **scree plot** shows both at a glance.',
  steps: [
    'Make `pca_all = PCA().fit(X_s)`: with no `n_components` it keeps all 13.',
    'Make `evr = pca_all.explained_variance_ratio_` and `cum = np.cumsum(evr)`, and print both rounded.',
    { text: 'Make `n_90`: the smallest number of components with `cum` at least 0.90. `np.argmax` finds the first True, at a 0-based position, so add 1:', code: 'n_90 = int(np.argmax(cum >= 0.90)) + 1' },
    'Make `pca90 = PCA(n_components=0.90).fit(X_s)`. A number between 0 and 1 means "keep enough components for this share"; print `pca90.n_components_`.',
    'Make `X_90 = pca90.transform(X_s)` and print the shape before and after.',
    'Draw the scree plot: `plt.bar` of `evr`, `plt.plot` of `cum` with markers, and a dashed line at 0.90.'
  ],
  practise: ['explained_variance_ratio_', 'np.cumsum', 'np.argmax', 'n_components=0.90', 'scree plot'],
  starter: { py: G_LOAD + G_SCALE + '\nfrom sklearn.decomposition import PCA\n' + YOURS + todo(A5) },
  solution: { py: G_LOAD + G_SCALE + '\nfrom sklearn.decomposition import PCA\n' + YOURS + A5 },
  checks: [
    { text: '`pca_all` is fitted on X_s with all 13 components', pts: 1,
      test: py('L.fitted(pca_all) and pca_all.n_components_ == 13 and L.np.allclose(pca_all.mean_, 0, atol=1e-9)', '"n_components_ = %s, mean_[:3] = %s" % (getattr(pca_all, "n_components_", None), L.np.round(getattr(pca_all, "mean_", L.np.zeros(3))[:3], 2).tolist())'),
      explain: '`PCA()` with no argument keeps min(rows, columns) = 13 components. Fit it on the **standardised** X_s (its means are 0), not on raw X.',
      fix: 'pca_all = PCA().fit(X_s)' },
    { text: '`evr` and `cum` are the explained variance ratios and their running total', pts: 2,
      test: py('L.np.shape(evr) == (13,) and L.np.allclose(evr, L.eig()[0] / L.eig()[0].sum()) and L.np.allclose(cum, L.np.cumsum(L.eig()[0]) / L.eig()[0].sum())', '"evr[:3] = %s, cum[:3] = %s" % (L.np.round(evr, 3)[:3].tolist(), L.np.round(cum, 3)[:3].tolist())'),
      explain: '`explained_variance_ratio_` is the eigenvalue share from Activity 3. `np.cumsum` adds them up: 0.36, 0.55, 0.67 … 1.0.',
      fix: 'evr = pca_all.explained_variance_ratio_\ncum = np.cumsum(evr)' },
    { text: '`n_90` is the number of components that keeps 90% of the variance', pts: 2,
      test: py('n_90 == int(L.np.argmax(L.np.cumsum(L.eig()[0]) / L.eig()[0].sum() >= 0.90)) + 1', '"n_90 = %r" % (n_90,)'),
      explain: '`cum >= 0.90` is False, False, …, True, True. `np.argmax` returns the position of the first True; positions start at 0, so the number of components is that position + 1. Here 7 components keep 89.3% and 8 keep 92.0%, so the answer is 8.',
      fix: 'n_90 = int(np.argmax(cum >= 0.90)) + 1' },
    { text: '`pca90` chose the same number of components by itself', pts: 1,
      test: py('L.fitted(pca90) and pca90.n_components_ == int(L.np.argmax(L.np.cumsum(L.eig()[0]) / L.eig()[0].sum() >= 0.90)) + 1', '"pca90.n_components_ = %s, n_90 = %s" % (getattr(pca90, "n_components_", None), n_90)'),
      explain: 'With `n_components=0.90`, scikit-learn keeps the fewest components whose shares add up to at least 90%: the same rule you wrote by hand.',
      fix: 'pca90 = PCA(n_components=0.90).fit(X_s)' },
    { text: '`X_90` is X_s reduced to those components', pts: 1,
      test: py('L.np.shape(X_90) == (178, pca90.n_components_) and L.np.allclose(X_90, pca90.transform(L.Xs()))', '"X_90 shape %s" % (L.np.shape(X_90),)'),
      explain: 'From 13 columns to 8, while keeping 92% of the variance: a smaller table that downstream models can use.',
      fix: 'X_90 = pca90.transform(X_s)' },
    { text: 'The scree plot is drawn', pts: 1, test: drew,
      explain: 'Look for the "elbow", where the bars stop dropping fast. Here it is around 3 components; the 90% rule asks for 8. Both are common ways to choose.',
      fix: 'plt.bar(range(1, 14), evr)\nplt.plot(range(1, 14), cum, marker="o")\nplt.axhline(0.90, linestyle="--")\nplt.show()' }
  ],
  quiz: [
    { q: '`cum` starts 0.36, 0.55, 0.67, 0.74. What share does the **third** component alone explain?',
      options: ['0.67', '0.12', '0.36', '0.74'],
      answer: 1, explain: 'The running total grows from 0.55 to 0.67, so the third component adds 0.67 − 0.55 = 0.12.' },
    { q: 'What does `PCA(n_components=3)` mean, compared with `PCA(n_components=0.3)`?',
      options: ['They are the same', '3 keeps exactly three components; 0.3 keeps enough components for 30% of the variance', '0.3 keeps 30% of the rows', '3 keeps 3% of the variance'],
      answer: 1, explain: 'An integer is a count; a float between 0 and 1 is a target share of variance.' }
  ]
},

/* ================================================================== 6 */
{
  id: 6, module: 'PCA with scikit-learn', topic: 'A 2-D map of the data, and new points', edit: 'py', art: 'img/act6.png',
  title: 'Draw a Map of the Wines',
  story: 'Two components keep about 55% of the variance, enough to draw every wine as a point on a flat map. Wines that are close on the map have similar chemistry. The lab then receives an **unlabelled wine** and wants a first guess at its cultivar. The rule for new data is simple and strict: use the **same** fitted scaler and the **same** fitted PCA, and only `transform`.',
  steps: [
    'Make `pcs = pd.DataFrame(Z, columns=["PC1", "PC2"])` and add `pcs["cultivar"] = y.values`.',
    'Make `centroids = pcs.groupby("cultivar").mean()`: the centre of each cultivar on the map.',
    'Make `kept = pca.explained_variance_ratio_.sum()`.',
    { text: 'Place the new wine on the map, then find the closest centroid:', code: 'new_wine = pd.DataFrame([[13.2, 3.3, 2.4, 21.0, 100, 1.7, 0.8, 0.45, 1.2, 7.5, 0.7, 1.7, 630]], columns=X.columns)\nnew_point = pca.transform(scaler.transform(new_wine))\ndistances = np.linalg.norm(centroids.values - new_point, axis=1)\nguess = centroids.index[np.argmin(distances)]' },
    'Draw the map: one scatter per cultivar with a legend, the centroids as black X markers, the new wine as a red star, and axis labels showing each component\'s share, e.g. "PC1 (36.2%)".'
  ],
  practise: ['DataFrame', 'groupby', 'transform on new data', 'np.linalg.norm', 'scatter'],
  starter: { py: G_LOAD + G_SCALE + G_PCA2 + YOURS + todo(A6) },
  solution: { py: G_LOAD + G_SCALE + G_PCA2 + YOURS + A6 },
  checks: [
    { text: '`pcs` has the columns PC1, PC2 and cultivar for all 178 wines', pts: 2,
      test: py('list(pcs.columns) == ["PC1", "PC2", "cultivar"] and len(pcs) == 178 and L.same_cols(pcs[["PC1", "PC2"]].values, L.Xs() @ L.eig()[1][:, :2], 1e-6) and (pcs["cultivar"].values == L.wine()["cultivar"].values).all()', '"columns %s, %d rows" % (list(pcs.columns), len(pcs))'),
      explain: 'Z is a NumPy array without names. Wrapping it in a DataFrame with named columns, plus the cultivar in the same row order, makes grouping and plotting easy.',
      fix: 'pcs = pd.DataFrame(Z, columns=["PC1", "PC2"])\npcs["cultivar"] = y.values' },
    { text: '`centroids` holds the mean PC1 and PC2 of each cultivar', pts: 1,
      test: py('L.np.allclose(centroids[["PC1", "PC2"]].values, pcs.groupby("cultivar")[["PC1", "PC2"]].mean().values) and list(centroids.index) == [1, 2, 3]', '"centroids = %s" % (centroids.round(2).to_dict(),)'),
      explain: 'Each centroid is the average position of one cultivar on the map. Three well separated centroids mean two components capture what makes the cultivars differ.',
      fix: 'centroids = pcs.groupby("cultivar").mean()' },
    { text: '`kept` is the share of variance in the two components (about 0.55)', pts: 1,
      test: py('abs(kept - L.eig()[0][:2].sum() / L.eig()[0].sum()) < 1e-9', '"kept = %r" % (kept,)'),
      explain: 'Use `explained_variance_ratio_` (shares that add up to 1), not `explained_variance_` (the eigenvalues themselves, here about 4.7 and 2.5).',
      fix: 'kept = pca.explained_variance_ratio_.sum()' },
    { text: '`new_point` is the new wine scaled **and** projected with the fitted objects', pts: 2,
      test: py('L.np.shape(new_point) == (1, 2) and L.np.allclose(new_point, pca.transform(scaler.transform(new_wine)))', '"new_point = %s" % (L.np.round(new_point, 2).tolist(),)'),
      explain: 'New data must go through **exactly** the same steps as the training data: the same scaler (with the training means and stds), then the same PCA. Skipping the scaler would put the wine far off the map, because its raw proline value is in the hundreds.',
      fix: 'new_point = pca.transform(scaler.transform(new_wine))' },
    { text: '`guess` is the cultivar whose centroid is closest to the new wine', pts: 1,
      test: py('guess == pcs.groupby("cultivar")[["PC1", "PC2"]].mean().index[L.np.argmin(L.np.linalg.norm(pcs.groupby("cultivar")[["PC1", "PC2"]].mean().values - pca.transform(scaler.transform(new_wine)), axis=1))]', '"guess = %r" % (guess,)'),
      explain: 'This is a "nearest centroid" classifier on the PCA map. It is only a first guess: the map keeps 55% of the information, not all of it.',
      fix: 'distances = np.linalg.norm(centroids.values - new_point, axis=1)\nguess = centroids.index[np.argmin(distances)]' },
    { text: 'The map is drawn', pts: 1, test: drew,
      explain: 'Labelling the axes with each component\'s share reminds the reader how much of the data the picture shows.',
      fix: 'for c in [1, 2, 3]:\n    part = pcs[pcs["cultivar"] == c]\n    plt.scatter(part["PC1"], part["PC2"], label="cultivar %d" % c)\nplt.legend()\nplt.show()' }
  ],
  quiz: [
    { q: 'A new wine arrives. Which line is right?',
      options: ['`PCA(2).fit_transform(new_wine)`', '`pca.transform(scaler.transform(new_wine))`', '`pca.fit_transform(scaler.fit_transform(new_wine))`', '`pca.transform(new_wine)`'],
      answer: 1, explain: 'Only `transform`, with the objects already fitted on the 178 wines. Fitting on one wine would invent a new scale and new directions.' },
    { q: 'Two wines are far apart on the PC1/PC2 map. What can you conclude?',
      options: ['They are surely different cultivars', 'Their chemistry differs along the main directions of variation', 'One of them is an outlier', 'Nothing: distances on a PCA map have no meaning'],
      answer: 1, explain: 'Distance on the map reflects difference in the strongest patterns. Wines can still differ in the 45% the map leaves out.' }
  ]
},

/* ================================================================== 7 */
{
  id: 7, module: 'PCA with scikit-learn', topic: 'Loadings: what a component means', edit: 'py', art: 'img/act7.png',
  title: 'What Does Each Component Mean?',
  story: 'A wine maker looks at the map and asks: "What **is** PC1?" The answer is in the **loadings**: the weight of each original measurement in each component (`pca.components_`). Measurements with large weights, positive or negative, define the component. Reading them turns an abstract axis into a story, such as "phenol-rich" or "deeply coloured".',
  steps: [
    { text: 'Make the loadings table, one row per measurement. `components_` has one **row** per component, so transpose it:', code: 'loadings = pd.DataFrame(pca.components_.T, index=X.columns, columns=["PC1", "PC2"])' },
    'Make `top5_pc1`: a list of the 5 measurement names with the largest **absolute** loading on PC1, largest first (`abs()`, `sort_values(ascending=False)`, `.index[:5].tolist()`).',
    'Make `top_pc2`: the measurement with the largest absolute loading on PC2.',
    'Make `norms = np.linalg.norm(pca.components_, axis=1)` (the length of each component) and `dot = pca.components_[0] @ pca.components_[1]`.',
    'Draw a biplot: the wines from `Z` as faint points coloured by `y`, and for each measurement an arrow from (0, 0) to 4 × its loadings with its name next to it.'
  ],
  practise: ['components_', 'loadings', 'abs().sort_values', 'orthogonal', 'biplot'],
  starter: { py: G_LOAD + G_SCALE + G_PCA2 + YOURS + todo(A7) },
  solution: { py: G_LOAD + G_SCALE + G_PCA2 + YOURS + A7 },
  checks: [
    { text: '`loadings` is 13 × 2, one row per measurement', pts: 2,
      test: py('loadings.shape == (13, 2) and list(loadings.index) == list(L.WX().columns) and list(loadings.columns) == ["PC1", "PC2"] and L.same_cols(loadings.values, L.eig()[1][:, :2])', '"loadings shape %s, index starts %s" % (loadings.shape, list(loadings.index[:2]))'),
      explain: '`pca.components_` is 2 × 13 (one row per component). Transposing gives 13 × 2, so each row is a measurement and you can read down a column.',
      fix: 'loadings = pd.DataFrame(pca.components_.T, index=X.columns, columns=["PC1", "PC2"])' },
    { text: '`top5_pc1` lists the 5 largest |loadings| on PC1, largest first', pts: 2,
      test: py('list(top5_pc1) == L.pd.Series(L.eig()[1][:, 0], index=L.WX().columns).abs().sort_values(ascending=False).index[:5].tolist()', '"top5_pc1 = %s" % (list(top5_pc1),)'),
      explain: 'A loading of −0.30 matters as much as +0.30: the sign only says the direction. So rank by `abs()`. PC1 is built from flavanoids, total phenols, OD280, proanthocyanins (+) and nonflavanoid phenols (−): it is a **phenol axis**.',
      fix: 'top5_pc1 = loadings["PC1"].abs().sort_values(ascending=False).index[:5].tolist()' },
    { text: '`top_pc2` is the strongest measurement on PC2', pts: 1,
      test: py('top_pc2 == L.pd.Series(L.eig()[1][:, 1], index=L.WX().columns).abs().idxmax()', '"top_pc2 = %r" % (top_pc2,)'),
      explain: 'PC2 is led by colour intensity and alcohol (with proline): a **colour and strength** axis, independent of the phenols.',
      fix: 'top_pc2 = loadings["PC2"].abs().idxmax()' },
    { text: 'Each component has length 1 (`norms`)', pts: 1,
      test: py('L.np.shape(norms) == (2,) and L.np.allclose(norms, 1)', '"norms = %s" % (L.np.round(norms, 3).tolist(),)'),
      explain: 'Components are **unit** vectors, so the loadings of one component, squared, add up to 1. Use `axis=1` to measure each row (component); `axis=0` would measure each measurement\'s pair of loadings.',
      fix: 'norms = np.linalg.norm(pca.components_, axis=1)' },
    { text: 'PC1 and PC2 are perpendicular (`dot` is 0)', pts: 1,
      test: py('L.np.ndim(dot) == 0 and abs(dot) < 1e-9', '"dot = %r" % (dot,)'),
      explain: 'Principal components are **orthogonal**: their dot product is 0. That is why their scores are uncorrelated, and why each new component adds information the previous ones did not have.',
      fix: 'dot = pca.components_[0] @ pca.components_[1]' },
    { text: 'The biplot is drawn', pts: 1, test: drew,
      explain: 'In a biplot, wines lie in the direction of the arrows of the measurements they are high in. Arrows pointing the same way are positively correlated measurements.',
      fix: 'for name, (a, b) in loadings.iterrows():\n    plt.arrow(0, 0, 4 * a, 4 * b, color="red")\n    plt.text(4.3 * a, 4.3 * b, name)\nplt.show()' }
  ],
  quiz: [
    { q: 'On PC1, flavanoids has loading +0.42 and nonflavanoid_phenols −0.30. A wine with a **high** PC1 score is likely…',
      options: ['High in flavanoids and low in nonflavanoid phenols', 'Low in flavanoids', 'High in both', 'Unrelated to either'],
      answer: 0, explain: 'A high score comes from being above average where the loading is positive and below average where it is negative.' },
    { q: 'What is the dot product of any two different principal components?',
      options: ['1', '0', 'Their explained variance', 'It depends on the data'],
      answer: 1, explain: 'Components are orthonormal: each has length 1 and every pair is perpendicular.' }
  ]
},

/* ================================================================== 8 */
{
  id: 8, module: 'PCA in practice', topic: 'PCA in a pipeline before a classifier', edit: 'py', art: 'img/act8.png',
  title: 'PCA Before a Classifier, Without Leaking',
  story: 'Can two components predict the cultivar as well as all 13 measurements? To find out honestly, PCA must be part of the model: it learns its directions from the **training** wines only, and the test wines are just transformed. A scikit-learn **pipeline** guarantees that: `fit` fits every step on the training data, and `score` only transforms the test data.',
  steps: [
    'Split with `train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)` into `X_train, X_test, y_train, y_test`.',
    { text: 'Build and train the model, then score it on the test set as `acc_pca2`:', code: 'model = make_pipeline(StandardScaler(), PCA(n_components=2), LogisticRegression(max_iter=1000))\nmodel.fit(X_train, y_train)' },
    'Make `full` = StandardScaler then LogisticRegression on all 13 measurements, fit it on the training set, and score it as `acc_full`.',
    'Make `no_scale` = PCA(2) then LogisticRegression **without** the scaler; fit it and score it as `acc_no_scale`.',
    'Print the three accuracies and draw them as a bar chart with the y-axis from 0 to 1.'
  ],
  practise: ['train_test_split', 'make_pipeline', 'PCA in a pipeline', 'LogisticRegression', 'data leakage'],
  starter: { py: G_LOAD + YOURS + todo(A8) },
  solution: { py: G_LOAD + YOURS + A8 },
  checks: [
    { text: 'The split has 124 training and 54 test wines, stratified', pts: 1,
      test: py('len(X_train) == 124 and len(X_test) == 54 and list(L.pd.Series(y_test).value_counts().sort_index().values) == [18, 21, 15]', '"%d training, %d test wines" % (len(X_train), len(X_test))'),
      explain: '`stratify=y` keeps the three cultivars in the same proportions in both parts, which matters with 178 wines.',
      fix: 'X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)' },
    { text: '`model` is StandardScaler → PCA(2) → LogisticRegression', pts: 1,
      test: py('[type(s).__name__ for s in model.named_steps.values()] == ["StandardScaler", "PCA", "LogisticRegression"] and model.named_steps["pca"].n_components == 2', '"steps: " + ", ".join(type(s).__name__ for s in model.named_steps.values())'),
      explain: 'The order matters: scale first, then reduce, then classify. `make_pipeline` names the steps after their classes in lower case: `standardscaler`, `pca`, `logisticregression`.',
      fix: 'model = make_pipeline(StandardScaler(), PCA(n_components=2), LogisticRegression(max_iter=1000))' },
    { text: 'The PCA inside `model` learned from the 124 training wines only', pts: 2,
      test: py('"pca" in model.named_steps and L.fitted(model.named_steps["pca"]) and model.named_steps["pca"].n_samples_ == 124', '"the PCA was fitted on %s wines" % (getattr(model.named_steps["pca"], "n_samples_", "no") if "pca" in model.named_steps else "no")'),
      explain: 'If PCA (or the scaler) sees the test wines while fitting, information about the test set leaks into the model and the test score is too optimistic. Inside a pipeline, `model.fit(X_train, y_train)` keeps every step to the training data.',
      fix: 'model.fit(X_train, y_train)' },
    { text: '`acc_pca2` is the pipeline\'s test accuracy', pts: 1,
      test: py('abs(acc_pca2 - L.make_pipeline(L.StandardScaler(), L.PCA(n_components=2), L.LogisticRegression(max_iter=1000)).fit(X_train, y_train).score(X_test, y_test)) < 1e-9', '"acc_pca2 = %.3f" % acc_pca2'),
      explain: 'With only 2 of 13 dimensions, the model still classifies about 94% of the unseen wines correctly: the two components hold most of what separates the cultivars.',
      fix: 'acc_pca2 = model.score(X_test, y_test)' },
    { text: '`acc_full` is the accuracy with all 13 standardised measurements', pts: 1,
      test: py('abs(acc_full - L.make_pipeline(L.StandardScaler(), L.LogisticRegression(max_iter=1000)).fit(X_train, y_train).score(X_test, y_test)) < 1e-9', '"acc_full = %.3f" % acc_full'),
      explain: 'All 13 measurements do a little better (about 98%). PCA trades a small loss for a much simpler model; with many more columns, that trade can even improve accuracy by removing noise.',
      fix: 'full = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))\nfull.fit(X_train, y_train)\nacc_full = full.score(X_test, y_test)' },
    { text: '`acc_no_scale` (PCA without scaling) is clearly worse', pts: 1,
      test: py('abs(acc_no_scale - L.make_pipeline(L.PCA(n_components=2), L.LogisticRegression(max_iter=1000)).fit(X_train, y_train).score(X_test, y_test)) < 1e-9 and acc_no_scale < acc_pca2', '"acc_no_scale = %.3f" % acc_no_scale'),
      explain: 'Without scaling, the two components are mostly proline and magnesium (Activity 2), so the model loses the phenol and colour information and drops to about 69%.',
      fix: 'no_scale = make_pipeline(PCA(n_components=2), LogisticRegression(max_iter=1000))\nno_scale.fit(X_train, y_train)\nacc_no_scale = no_scale.score(X_test, y_test)' },
    { text: 'The bar chart is drawn', pts: 1, test: drew,
      explain: 'Comparing models on one chart, on the same test set, is how you justify a choice to someone else.',
      fix: 'plt.bar(["PCA(2)", "all 13", "no scaling"], [acc_pca2, acc_full, acc_no_scale])\nplt.ylim(0, 1)\nplt.show()' }
  ],
  quiz: [
    { q: 'Which order is correct inside the pipeline?',
      options: ['PCA → StandardScaler → classifier', 'StandardScaler → PCA → classifier', 'classifier → PCA', 'StandardScaler → classifier → PCA'],
      answer: 1, explain: 'PCA needs scaled inputs, and the classifier needs PCA\'s output.' },
    { q: 'A classmate runs `PCA(2).fit_transform(X_s)` on all 178 wines and **then** splits. What is wrong?',
      options: ['Nothing', 'The test wines helped choose the components: leakage, so the test score is optimistic', 'PCA must come after the classifier', 'The split must be 50/50'],
      answer: 1, explain: 'Any step that learns from data (scaler, PCA, imputer) must be fitted on the training part only. Pipelines do this for you.' }
  ]
},

/* ================================================================== 9 */
{
  id: 9, module: 'PCA in practice', topic: 'Compression and reconstruction', edit: 'py', art: 'img/act9.png',
  data: ['digits.csv'],
  title: 'Compress Handwritten Digits',
  story: 'A post office scanner stores every handwritten digit as an **8 × 8 image**: 64 pixel values from 0 (white) to 16 (black). Neighbouring pixels are strongly correlated, so PCA can describe each image with far fewer numbers. `transform` compresses an image to its scores; `inverse_transform` rebuilds an approximate image from them. The **reconstruction error** tells you what was lost.',
  steps: [
    'Make `pca20 = PCA(n_components=20).fit(D)` and `codes = pca20.transform(D)`. (Pixels share one scale, so no scaler.)',
    { text: 'Rebuild the images and measure the loss:', code: 'D_back = pca20.inverse_transform(codes)\nerr20 = np.mean((D - D_back) ** 2)\nkept20 = pca20.explained_variance_ratio_.sum()' },
    'Make `ratio = D.shape[1] / codes.shape[1]`: how many times fewer numbers each image needs.',
    'For each `k` in `ks = [2, 5, 10, 20, 30, 40]`, fit `PCA(n_components=k)` on D, rebuild D, and append the mean squared error to a list `errors`.',
    'Make `n_for_90 = PCA(n_components=0.90).fit(D).n_components_`.',
    'Show 6 digits with `plt.subplots(2, 6)`: `D[i].reshape(8, 8)` on the top row and `D_back[i].reshape(8, 8)` below, with `cmap="gray_r"`.'
  ],
  practise: ['transform', 'inverse_transform', 'reconstruction error', 'compression ratio', 'imshow'],
  starter: { py: G_DIGITS + YOURS + todo(A9) },
  solution: { py: G_DIGITS + YOURS + A9 },
  checks: [
    { text: '`pca20` keeps 20 components fitted on all 1797 digits, and `codes` is 1797 × 20', pts: 2,
      test: py('L.fitted(pca20) and pca20.n_components_ == 20 and pca20.n_samples_ == 1797 and L.np.shape(codes) == (1797, 20) and L.np.allclose(codes, pca20.transform(L.digits()[0]))', '"n_components_ = %s, codes shape %s" % (getattr(pca20, "n_components_", None), L.np.shape(codes))'),
      explain: 'Each image becomes 20 scores instead of 64 pixels. The 20 components are themselves 8 × 8 "basis images", and every digit is approximately a weighted sum of them.',
      fix: 'pca20 = PCA(n_components=20).fit(D)\ncodes = pca20.transform(D)' },
    { text: '`D_back` is the reconstruction: back to 64 pixels', pts: 1,
      test: py('L.np.shape(D_back) == (1797, 64) and L.np.allclose(D_back, pca20.inverse_transform(pca20.transform(L.digits()[0])))', '"D_back shape %s" % (L.np.shape(D_back),)'),
      explain: '`inverse_transform` multiplies the scores by the components and adds the mean back. The result has the original shape but only the information the 20 components kept.',
      fix: 'D_back = pca20.inverse_transform(codes)' },
    { text: '`err20` is the mean **squared** error per pixel, and `kept20` the variance kept', pts: 2,
      test: py('abs(err20 - L.np.mean((L.digits()[0] - pca20.inverse_transform(pca20.transform(L.digits()[0]))) ** 2)) < 1e-9 and abs(kept20 - pca20.explained_variance_ratio_.sum()) < 1e-12', '"err20 = %.3f, kept20 = %.3f" % (err20, kept20)'),
      explain: 'Square the differences, then average over all pixels of all images. With 20 of 64 components the error is about 2 (on a 0–16 scale) and 89% of the variance is kept. The squared error is exactly the variance PCA throws away.',
      fix: 'err20 = np.mean((D - D_back) ** 2)\nkept20 = pca20.explained_variance_ratio_.sum()' },
    { text: '`ratio` is 3.2 (64 pixels stored as 20 numbers)', pts: 1,
      test: py('abs(ratio - 3.2) < 1e-9', '"ratio = %r" % (ratio,)'),
      explain: 'Original size divided by compressed size. (A real codec would also store the 20 components and the mean once, which is small next to 1797 images.)',
      fix: 'ratio = D.shape[1] / codes.shape[1]' },
    { text: '`errors` holds the error for k = 2, 5, 10, 20, 30, 40 and falls as k grows', pts: 1,
      test: py('len(errors) == 6 and all(abs(e - r) < 1e-3 * r + 1e-6 for e, r in zip(errors, [L.np.mean((L.digits()[0] - p.inverse_transform(p.transform(L.digits()[0]))) ** 2) for p in [L.PCA(n_components=k, svd_solver="full").fit(L.digits()[0]) for k in [2, 5, 10, 20, 30, 40]]])) and all(a > b for a, b in zip(errors, errors[1:]))', '"errors = %s" % ([round(float(e), 2) for e in errors],)'),
      explain: 'More components keep more detail, so the error always drops, quickly at first and then slowly: the same shape as the scree plot.',
      fix: 'errors = []\nfor k in ks:\n    p = PCA(n_components=k).fit(D)\n    errors.append(np.mean((D - p.inverse_transform(p.transform(D))) ** 2))' },
    { text: '`n_for_90` is the number of components that keeps 90% of the variance', pts: 1,
      test: py('n_for_90 == L.PCA(n_components=0.90).fit(L.digits()[0]).n_components_', '"n_for_90 = %r" % (n_for_90,)'),
      explain: 'About 21 of 64 components keep 90% of what varies between the images: two thirds of the pixels are largely redundant.',
      fix: 'n_for_90 = PCA(n_components=0.90).fit(D).n_components_' },
    { text: 'The originals and reconstructions are drawn', pts: 1, test: drew,
      explain: 'Seeing is believing: the digits rebuilt from 20 numbers are slightly blurry but every one is still readable.',
      fix: 'fig, axes = plt.subplots(2, 6)\nfor i in range(6):\n    axes[0, i].imshow(D[i].reshape(8, 8), cmap="gray_r")\n    axes[1, i].imshow(D_back[i].reshape(8, 8), cmap="gray_r")\nplt.show()' }
  ],
  quiz: [
    { q: 'What does `inverse_transform` return?',
      options: ['The original data, exactly', 'An approximation of the original data, rebuilt from the kept components', 'The components themselves', 'The explained variance'],
      answer: 1, explain: 'It is exact only when every component is kept. With fewer, the part along the dropped directions is lost.' },
    { q: 'Why is no StandardScaler used on the pixels?',
      options: ['Pixels cannot be scaled', 'All pixels share one unit (ink, 0 to 16); scaling would blow up the noise of almost-always-white border pixels', 'PCA scales automatically', 'It would change the labels'],
      answer: 1, explain: 'When columns share a unit and their variance is meaningful, leave them as they are. Centring, which PCA does itself, is enough.' }
  ]
},

/* ================================================================== 10 */
{
  id: 10, module: 'PCA in practice', topic: 'Choosing the number of components with cross-validation', edit: 'py', art: 'img/act10.png',
  title: 'Let Cross-Validation Choose k',
  story: 'The post office wants a digit reader: PCA, then a **k-nearest-neighbours** classifier. How many components should PCA keep? Too few and the digits blur together; too many and KNN measures distance in noisy directions. Instead of guessing, treat the number of components as a **hyperparameter** and let 5-fold cross-validation on the training set choose it. The test set stays locked away until the end.',
  steps: [
    'Split `D` and `labels` with `test_size=0.25, stratify=labels, random_state=42` into `D_train, D_test, l_train, l_test`.',
    { text: 'Build the pipeline and the grid search, and fit it on the training set:', code: 'pipe = make_pipeline(PCA(random_state=42), KNeighborsClassifier())\ngrid = GridSearchCV(pipe, {"pca__n_components": [2, 5, 10, 20, 30, 40]}, cv=5)\ngrid.fit(D_train, l_train)' },
    'Make `best_k = grid.best_params_["pca__n_components"]` and `cv_scores = grid.cv_results_["mean_test_score"]`.',
    'Make `test_acc = grid.score(D_test, l_test)`, and `acc_raw`: a plain `KNeighborsClassifier()` fitted on `D_train` and scored on the test set.',
    'Plot `cv_scores` against `[2, 5, 10, 20, 30, 40]` with markers and axis labels.'
  ],
  practise: ['GridSearchCV', 'pca__n_components', 'cross-validation', 'KNeighborsClassifier', 'best_params_'],
  starter: { py: G_DIGITS + YOURS + todo(A10) },
  solution: { py: G_DIGITS + YOURS + A10 },
  checks: [
    { text: 'The split has 1347 training and 450 test images', pts: 1,
      test: py('len(D_train) == 1347 and len(D_test) == 450 and len(l_test) == 450', '"%d training, %d test images" % (len(D_train), len(D_test))'),
      explain: 'Hold out a quarter of the images before any tuning, so the final score is measured on images that played no part in choosing k.',
      fix: 'D_train, D_test, l_train, l_test = train_test_split(D, labels, test_size=0.25, stratify=labels, random_state=42)' },
    { text: '`grid` searches 2, 5, 10, 20, 30, 40 components of a PCA → KNN pipeline with 5 folds', pts: 1,
      test: py('[type(s).__name__ for s in grid.estimator.named_steps.values()] == ["PCA", "KNeighborsClassifier"] and list(grid.param_grid["pca__n_components"]) == [2, 5, 10, 20, 30, 40] and grid.cv == 5', '"steps %s, grid %s, cv %s" % ([type(s).__name__ for s in grid.estimator.named_steps.values()], grid.param_grid, grid.cv)'),
      explain: 'The parameter name is the step name, two underscores, then the parameter: `pca__n_components`. GridSearchCV fits the whole pipeline once per value and fold: 6 × 5 = 30 fits.',
      fix: 'pipe = make_pipeline(PCA(random_state=42), KNeighborsClassifier())\ngrid = GridSearchCV(pipe, {"pca__n_components": [2, 5, 10, 20, 30, 40]}, cv=5)' },
    { text: 'The grid search was fitted on the 1347 training images only', pts: 2,
      test: py('hasattr(grid, "best_estimator_") and grid.best_estimator_.named_steps["pca"].n_samples_ == 1347', '"the final PCA was fitted on %s images" % (grid.best_estimator_.named_steps["pca"].n_samples_ if hasattr(grid, "best_estimator_") else "no")'),
      explain: 'Fitting the search on all 1797 images would let the test images influence the choice of k, and the test score would no longer be an honest estimate.',
      fix: 'grid.fit(D_train, l_train)' },
    { text: '`best_k` and `cv_scores` come from the search', pts: 1,
      test: py('len(cv_scores) == 6 and L.np.allclose(cv_scores, grid.cv_results_["mean_test_score"]) and best_k == [2, 5, 10, 20, 30, 40][int(L.np.argmax(cv_scores))]', '"best_k = %r, cv_scores = %s" % (best_k, L.np.round(cv_scores, 3).tolist())'),
      explain: 'Accuracy rises fast from 2 to 10 components and peaks around 20: enough to tell the digits apart, while the noisiest directions are dropped.',
      fix: 'best_k = grid.best_params_["pca__n_components"]\ncv_scores = grid.cv_results_["mean_test_score"]' },
    { text: '`test_acc` is the tuned model\'s accuracy on the test set', pts: 1,
      test: py('abs(test_acc - grid.score(D_test, l_test)) < 1e-9 and test_acc > 0.9', '"test_acc = %.3f (best cross-validation score %.3f)" % (test_acc, grid.best_score_)'),
      explain: '`grid.score` uses the best pipeline, refitted on the whole training set. `grid.best_score_` is the cross-validation score, not the test score.',
      fix: 'test_acc = grid.score(D_test, l_test)' },
    { text: '`acc_raw` is plain KNN on all 64 pixels', pts: 1,
      test: py('abs(acc_raw - L.KNeighborsClassifier().fit(D_train, l_train).score(D_test, l_test)) < 1e-9', '"acc_raw = %.3f" % acc_raw'),
      explain: 'With about a third of the numbers, the PCA pipeline matches plain KNN (both near 98%), and it predicts faster because distances are computed in 20 dimensions instead of 64.',
      fix: 'acc_raw = KNeighborsClassifier().fit(D_train, l_train).score(D_test, l_test)' },
    { text: 'The cross-validation curve is drawn', pts: 1, test: drew,
      explain: 'A validation curve shows the trade-off and how flat the top is: anything from 20 to 40 components works about equally well.',
      fix: 'plt.plot([2, 5, 10, 20, 30, 40], cv_scores, marker="o")\nplt.show()' }
  ],
  quiz: [
    { q: 'In `GridSearchCV(pipe, {"pca__n_components": [...]})`, what does `pca__` refer to?',
      options: ['A PCA keyword', 'The name of the pipeline step whose parameter is tuned', 'A private attribute', 'The scoring method'],
      answer: 1, explain: '`make_pipeline` names each step after its class in lower case; `step__param` reaches into that step.' },
    { q: 'Why choose k with cross-validation instead of the test set?',
      options: ['It is faster', 'Choosing k on the test set would make the test score optimistic: the test set must stay unseen', 'The test set is too small to score', 'Cross-validation always picks a smaller k'],
      answer: 1, explain: 'Every decision made with the test set leaks a little of it into the model. Tune on training folds, then report the test score once.' }
  ]
}
];
