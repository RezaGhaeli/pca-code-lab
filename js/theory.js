/*
   Optional theory for each activity (LAB.theory = true loads this file). Nothing here is graded.
   THEORY[id] = { title, intro, sections: [{ id, h, body, formula, example: { code, note } }], takeaways, links }
   links = { stepNumber: 'sectionId' } puts a "Why?" link on that step of the activity.
   Every example runs in the browser with ▶ Run (the same Python as the lab; wine.csv and digits.csv are there).
*/
const THEORY = {

/* ------------------------------------------------------------------ 1 */
1: {
  title: 'Correlated measurements and the idea behind PCA',
  intro: "The wine data has 13 measurements per wine. Many of them rise and fall together, so the data really has fewer than 13 independent “stories”. PCA finds those stories.",
  links: { 2: 'features', 4: 'corr', 5: 'pairs', 6: 'corr' },
  sections: [
    { id: 'features', h: 'Features, observations and the data matrix',
      body: [
        "Each row is an **observation** (one wine) and each column a **feature** (one measurement). Stacked together they form the data matrix **X**, with *n* rows and *p* columns: here 178 × 13.",
        "The label `cultivar` is not a feature. PCA is **unsupervised**: it looks only at X and never at the answer we might later want to predict. Keeping the label apart lets us check afterwards whether the components separate the cultivars on their own."
      ],
      formula: 'X  is  n × p   (n = 178 wines, p = 13 measurements)' },
    { id: 'corr', h: 'What a correlation tells you',
      body: [
        "The **Pearson correlation** *r* measures how closely two columns follow a straight line. It runs from −1 to +1:",
        "- *r* near +1: when one goes up, the other goes up\n- *r* near −1: when one goes up, the other goes down\n- *r* near 0: no straight-line relationship",
        "The **sign** gives the direction and the **size** |r| the strength, so −0.92 is as strong as +0.92. That is why the lab ranks partners by `abs()`."
      ],
      formula: ['r(x, y) = cov(x, y) / (sd(x) · sd(y))', 'cov(x, y) = Σ (xᵢ − x̄)(yᵢ − ȳ) / (n − 1)'],
      example: { code: String.raw`import numpy as np

rng = np.random.default_rng(0)
x = rng.normal(size=200)
same = 2 * x + rng.normal(scale=0.3, size=200)     # follows x
opposite = -x + rng.normal(scale=0.3, size=200)    # goes the other way
unrelated = rng.normal(size=200)                   # ignores x

for name, v in [("same", same), ("opposite", opposite), ("unrelated", unrelated)]:
    print(f"r(x, {name:9}) = {np.corrcoef(x, v)[0, 1]:+.2f}")`,
        note: "Two columns with |r| close to 1 carry almost the same information: knowing one, you can nearly predict the other. That redundancy is what PCA compresses." } },
    { id: 'pairs', h: 'Counting pairs in a correlation matrix',
      body: [
        "The correlation matrix is **symmetric** (r(a, b) = r(b, a)) and its diagonal is all 1s (every column correlates perfectly with itself). So each pair appears twice, and the diagonal is not a pair at all.",
        "To count each pair once, keep only the part **above** the diagonal. `np.triu(M, k=1)` sets everything on and below the diagonal to zero (or False). With *p* columns there are *p(p − 1)/2* pairs: 78 for the wine data."
      ],
      formula: 'pairs = p (p − 1) / 2 = 13 · 12 / 2 = 78',
      example: { code: String.raw`import numpy as np

M = np.array([[1.0, 0.8, -0.7],
              [0.8, 1.0,  0.1],
              [-0.7, 0.1, 1.0]])
strong = np.abs(M) > 0.6
print(strong)                      # the diagonal and both copies count
print(np.triu(strong, k=1))        # above the diagonal only
print("strong pairs:", np.triu(strong, k=1).sum())` } },
    { id: 'idea', h: 'The idea of PCA in one picture',
      body: [
        "Imagine the wines as a cloud of 178 points in 13 dimensions. PCA **rotates the axes** so that the first new axis (PC1) points along the direction where the cloud is most spread out, the second (PC2) along the next most spread-out direction at a right angle to the first, and so on.",
        "When the measurements are strongly correlated, the cloud is long and thin: a few new axes describe almost all of it, and the rest are close to flat. Keeping only those few axes is **dimensionality reduction**."
      ] }
  ],
  takeaways: [
    'Correlated features repeat each other; PCA turns them into fewer, uncorrelated components.',
    'Judge a correlation by its size |r|; the sign only gives its direction.',
    'PCA never sees the label: it is unsupervised.'
  ]
},

/* ------------------------------------------------------------------ 2 */
2: {
  title: 'Variance, units and standardisation',
  intro: "PCA looks for the directions of **largest variance**. If one column is measured in big units, its variance is huge and it wins, whatever it actually means.",
  links: { 1: 'variance', 2: 'variance', 3: 'zscore', 4: 'why' },
  sections: [
    { id: 'variance', h: 'Variance depends on the units',
      body: [
        "Variance is the average squared distance from the mean. Because the distances are **squared**, changing the units changes the variance by the square of the conversion factor: metres → centimetres multiplies it by 100² = 10 000.",
        "In the wine data, `proline` runs into the hundreds and thousands while `hue` stays around 1, so their variances differ by a factor of about 10⁶. That gap says nothing about which measurement matters more."
      ],
      formula: 'var(x) = Σ (xᵢ − x̄)² / (n − 1)        var(c · x) = c² · var(x)',
      example: { code: String.raw`import numpy as np

height_m = np.array([1.62, 1.75, 1.80, 1.68, 1.91])
height_cm = height_m * 100

print("variance in metres:      ", height_m.var(ddof=1).round(4))
print("variance in centimetres: ", height_cm.var(ddof=1).round(1))
print("ratio:", (height_cm.var(ddof=1) / height_m.var(ddof=1)).round())`,
        note: "Same people, same heights, a variance 10 000 times bigger. PCA would treat the centimetre column as 10 000 times more important." } },
    { id: 'zscore', h: 'Standardising: the z-score',
      body: [
        "**Standardising** subtracts each column's mean and divides by its standard deviation. Every column then has mean 0 and standard deviation 1, so no column wins just because of its units. The result is unitless: “how many standard deviations above or below average”.",
        "`StandardScaler` does this per column. It divides by the **population** standard deviation (`ddof=0`), so `X_s.std(axis=0)` prints exactly 1."
      ],
      formula: 'zᵢⱼ = (xᵢⱼ − mean of column j) / sd of column j',
      example: { code: String.raw`import numpy as np
from sklearn.preprocessing import StandardScaler

X = np.array([[1.0, 200.0], [2.0, 400.0], [3.0, 900.0], [4.0, 500.0]])
manual = (X - X.mean(axis=0)) / X.std(axis=0)      # ddof=0, like StandardScaler
auto = StandardScaler().fit_transform(X)

print(auto.round(3))
print("same as manual:", np.allclose(manual, auto))
print("means:", auto.mean(axis=0).round(6), " sds:", auto.std(axis=0))` } },
    { id: 'why', h: 'Why PCA needs it',
      body: [
        "On raw data, PC1 simply points along the column with the largest variance. In the lab, unscaled PCA puts about 99.8% of the variance on PC1, and PC1 is almost exactly `proline`. That is not a discovery, just the units talking.",
        "After standardising, every column starts with the same variance (1), and PCA can find directions where **several** columns move together. Rule of thumb: standardise whenever the columns use different units. You can skip it when all columns share one unit and scale, such as the pixels in Activity 9."
      ],
      example: { code: String.raw`import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(1)
a = rng.normal(size=300)
X = np.column_stack([a + rng.normal(scale=.5, size=300),            # small units
                     1000 * (a + rng.normal(scale=.5, size=300)),   # same story, huge units
                     rng.normal(size=300)])                         # noise

for name, data in [("raw", X), ("scaled", StandardScaler().fit_transform(X))]:
    p = PCA().fit(data)
    print(name, "share of each PC:", p.explained_variance_ratio_.round(3))
    print("     PC1 weights:", p.components_[0].round(2))`,
        note: "Raw: PC1 is just column 2. Scaled: PC1 uses columns 1 and 2 together, the real shared story." } }
  ],
  takeaways: [
    'Variance grows with the square of the units, so raw variances are not comparable.',
    'Standardise (mean 0, sd 1) before PCA when columns have different units.',
    'Fit the scaler on training data only; Activity 8 shows why.'
  ]
},

/* ------------------------------------------------------------------ 3 */
3: {
  title: 'Covariance, eigenvectors and eigenvalues',
  intro: "PCA by hand takes three steps: build the covariance matrix, find its eigenvectors (the directions) and eigenvalues (the spread along each), then sort them by size.",
  links: { 1: 'cov', 2: 'eig', 3: 'order', 4: 'share', 5: 'eig' },
  sections: [
    { id: 'cov', h: 'The covariance matrix',
      body: [
        "The covariance matrix **C** holds the covariance of every pair of columns: entry (j, k) says how columns j and k vary together, and the diagonal holds each column's variance. With *p* columns it is *p × p* and symmetric.",
        "For centred data it is a single matrix product. For **standardised** data each column has variance 1, so C is the correlation matrix (up to the n versus n − 1 factor)."
      ],
      formula: ['C = Xᶜᵀ Xᶜ / (n − 1)      (Xᶜ = X with each column centred)', 'np.cov(X, rowvar=False)  →  p × p'],
      example: { code: String.raw`import numpy as np

X = np.array([[2.0, 1.0], [3.0, 3.0], [4.0, 3.5], [5.0, 6.0], [6.0, 6.5]])
Xc = X - X.mean(axis=0)
C_manual = Xc.T @ Xc / (len(X) - 1)
C_numpy = np.cov(X, rowvar=False)      # rowvar=False: columns are the variables

print(C_numpy.round(3))
print("same:", np.allclose(C_manual, C_numpy))`,
        note: "Without `rowvar=False`, NumPy treats each **row** as a variable and returns a 5 × 5 matrix, which is a common mistake." } },
    { id: 'eig', h: 'Eigenvectors and eigenvalues',
      body: [
        "An **eigenvector** v of C is a direction that C only stretches, never turns: C v points the same way as v. The stretch factor λ is its **eigenvalue**.",
        "For a covariance matrix this has a direct meaning: the eigenvectors are the **principal directions**, and each eigenvalue is the **variance of the data along its eigenvector**. The eigenvector with the largest λ is PC1.",
        "C is symmetric, so its eigenvalues are real and ≥ 0, and its eigenvectors are **perpendicular** to each other. `np.linalg.eigh` is NumPy's solver for symmetric matrices. It returns the eigenvectors as the **columns** of a matrix and scales each to length 1."
      ],
      formula: 'C v = λ v        (v ≠ 0,  ‖v‖ = 1)',
      example: { code: String.raw`import numpy as np

C = np.array([[2.0, 1.2],
              [1.2, 1.0]])
vals, vecs = np.linalg.eigh(C)
print("eigenvalues:", vals.round(3))
for k in range(2):
    v = vecs[:, k]                                  # a COLUMN is one eigenvector
    print(f"v{k} = {v.round(3)}   C @ v = {(C @ v).round(3)}   λ·v = {(vals[k] * v).round(3)}")
print("perpendicular? v0 · v1 =", round(vecs[:, 0] @ vecs[:, 1], 10))` } },
    { id: 'order', h: 'Sorting from largest to smallest',
      body: [
        "`eigh` returns the eigenvalues in **ascending** order, but PCA wants the largest first. Get the order once with `np.argsort(eigvals)[::-1]`, then apply that same order to the eigenvalues **and** to the columns of the eigenvector matrix (`eigvecs[:, order]`), so each eigenvalue stays with its own eigenvector.",
        "Common slip: `eigvecs[order]` reorders the **rows** (the features), which scrambles every eigenvector."
      ],
      example: { code: String.raw`import numpy as np

vals = np.array([0.3, 2.9, 1.1])
vecs = np.eye(3)                 # pretend column k belongs to vals[k]
order = np.argsort(vals)[::-1]
print("order:", order)
print("sorted values:", vals[order])
print("columns moved with them:\n", vecs[:, order])` } },
    { id: 'share', h: 'Share of variance and the Kaiser rule',
      body: [
        "The eigenvalues add up to the **total variance**, which is the trace of C. On standardised data every column contributes 1, so the total is *p* = 13. The share explained by component k is λₖ divided by that total.",
        "The **Kaiser rule** keeps components with λ > 1, meaning each one explains more than a single original standardised column would. It is a quick heuristic, not a law; Activities 5 and 10 show better ways to choose."
      ],
      formula: ['Σ λₖ = trace(C) = p  (standardised data)', 'share of PCₖ = λₖ / Σ λ'] }
  ],
  takeaways: [
    'Eigenvectors of the covariance matrix are the principal directions; eigenvalues are the variances along them.',
    'eigh returns eigenvectors as columns, smallest eigenvalue first; reorder the columns.',
    'The eigenvalues sum to the total variance (13 for standardised wine data).'
  ]
},

/* ------------------------------------------------------------------ 4 */
4: {
  title: 'Projection, scikit-learn’s PCA and the sign of a component',
  intro: "Once you have the directions, every wine gets new coordinates, its **scores**, by projecting it onto them. scikit-learn's PCA does the same work in one call.",
  links: { 1: 'project', 2: 'sklearn', 3: 'sign', 4: 'scorevar' },
  sections: [
    { id: 'project', h: 'Projecting onto the components',
      body: [
        "The score of a wine on a component is the **dot product** of its standardised measurements with the component's unit vector: a weighted sum of the 13 values, using the eigenvector's entries as weights.",
        "Doing this for all wines and the first *k* components at once is a single matrix product. With W = the first k eigenvectors as columns (p × k), the scores are n × k."
      ],
      formula: ['zᵢₖ = Σⱼ xᵢⱼ · wⱼₖ', 'Z = X_s · W      (n × p) · (p × k) = (n × k)'],
      example: { code: String.raw`import numpy as np

X = np.array([[2.0, 2.0], [-1.0, -1.2], [1.0, 0.8], [-2.0, -1.6]])   # already centred
w = np.array([1, 1]) / np.sqrt(2)          # unit vector along the diagonal
print("scores on w:", (X @ w).round(3))
print("w has length", round(np.linalg.norm(w), 6))`,
        note: "Points lying along the diagonal get large scores; the score is how far along w each point sits." } },
    { id: 'sklearn', h: 'What PCA.fit does',
      body: [
        "`PCA(n_components=k).fit(X)` centres the data (saving `mean_`), finds the principal directions using the **singular value decomposition** (the same directions as the eigenvectors of C, computed more stably), and stores:",
        "- `components_`: one **row** per component (k × p), the transpose of your W\n- `explained_variance_`: the eigenvalues\n- `explained_variance_ratio_`: their shares",
        "`transform` then computes (X − mean_) · components_ᵀ. PCA centres the data but **does not scale it**; that is the StandardScaler's job."
      ],
      example: { code: String.raw`import numpy as np
from sklearn.decomposition import PCA

rng = np.random.default_rng(2)
X = rng.normal(size=(100, 3)) @ np.array([[3, 1, 0], [0, 1, 0], [0, 0.3, 0.2]])
pca = PCA().fit(X)

vals, vecs = np.linalg.eigh(np.cov(X, rowvar=False))
vals, vecs = vals[::-1], vecs[:, ::-1]
print("eigenvalues :", vals.round(4))
print("sklearn     :", pca.explained_variance_.round(4))
print("|components_| equal |eigvecs.T|?", np.allclose(abs(pca.components_), abs(vecs.T)))` } },
    { id: 'sign', h: 'Why a component can flip sign',
      body: [
        "If v is an eigenvector, so is −v: C(−v) = λ(−v). Both point along the same **line**, just in opposite directions, and different algorithms pick different signs. So your hand-made PC1 may be scikit-learn's PC1 times −1.",
        "A flip mirrors the map but changes **nothing** about the variance, distances or meaning. That is why the lab compares components with signs allowed to differ, and why you should never read meaning into the sign alone, only into **which** features share a sign."
      ],
      example: { code: String.raw`import numpy as np

C = np.array([[2.0, 1.2], [1.2, 1.0]])
vals, vecs = np.linalg.eigh(C)
v = vecs[:, 1]
print("C @ v  =", (C @ v).round(3), "  λ v  =", (vals[1] * v).round(3))
print("C @ -v =", (C @ -v).round(3), "  λ(-v) =", (vals[1] * -v).round(3))` } },
    { id: 'scorevar', h: 'The variance of the scores is the eigenvalue',
      body: [
        "Project the data onto PC1 and take the variance of those scores: you get λ₁ exactly. That is the precise meaning of “PC1 explains the most variance”, and the lab checks it with `scores[:, 0].var(ddof=1)`.",
        "Use `ddof=1` to match `np.cov` and `explained_variance_`, which both divide by n − 1."
      ],
      formula: 'var(Z[:, k]) = λₖ' }
  ],
  takeaways: [
    'Scores = standardised data × eigenvectors; each score is a weighted sum.',
    'components_ stores one component per row (the transpose of the eigenvector matrix).',
    'v and −v are the same component; compare components while ignoring the sign.'
  ]
},

/* ------------------------------------------------------------------ 5 */
5: {
  title: 'Choosing how many components to keep',
  intro: "Keeping all 13 components only rotates the data. The point of PCA is to keep **fewer**, so you need a rule for how many.",
  links: { 2: 'evr', 3: 'evr', 4: 'rules', 6: 'scree' },
  sections: [
    { id: 'evr', h: 'Explained variance and its running total',
      body: [
        "`explained_variance_ratio_` gives each component's share of the total variance, largest first. Its **cumulative sum** says how much of the total the first k components keep together.",
        "To find the first k that reaches a threshold, compare the running total with the threshold and find the first True. `np.argmax` returns a 0-based **position**, so add 1 to get a count."
      ],
      formula: 'kept(k) = (λ₁ + … + λₖ) / (λ₁ + … + λₚ)',
      example: { code: String.raw`import numpy as np

evr = np.array([0.45, 0.25, 0.12, 0.08, 0.05, 0.03, 0.02])
cum = np.cumsum(evr)
print("cumulative:", cum.round(2))
print("first position ≥ 0.90:", np.argmax(cum >= 0.90))
print("components needed:   ", np.argmax(cum >= 0.90) + 1)` } },
    { id: 'scree', h: 'The scree plot',
      body: [
        "A **scree plot** shows the share of each component as bars, often with the running total as a line. It usually drops steeply and then flattens. The bend, the **elbow**, is where extra components start to add only small amounts.",
        "The name comes from geology: scree is the rubble at the foot of a cliff. The steep part is the signal; the flat rubble is mostly noise."
      ],
      example: { code: String.raw`import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

rng = np.random.default_rng(3)
hidden = rng.normal(size=(300, 3))                    # 3 real stories…
X = hidden @ rng.normal(size=(3, 10)) + 0.3 * rng.normal(size=(300, 10))   # …seen through 10 columns
evr = PCA().fit(X).explained_variance_ratio_

k = np.arange(1, 11)
plt.bar(k, evr, label="share")
plt.plot(k, np.cumsum(evr), "o-", color="black", label="running total")
plt.axhline(0.9, ls="--", color="gray")
plt.xlabel("component"); plt.ylabel("share of variance"); plt.legend()
plt.title("The elbow sits at 3: the number of hidden stories")
plt.show()`,
        note: "The data was built from 3 hidden factors plus noise, and the scree plot finds them." } },
    { id: 'rules', h: 'Four ways to choose k',
      body: [
        "1. **Threshold**: keep enough components for 90% or 95% of the variance. `PCA(n_components=0.90)` does it for you: a number between 0 and 1 means “this share”, and `n_components_` reports the k it chose.\n2. **Elbow**: stop where the scree plot flattens.\n3. **Kaiser**: on standardised data, keep λ > 1.\n4. **Let the task decide**: when PCA feeds a model, try several k and keep the one that cross-validates best (Activity 10).",
        "The rules often disagree: on the wine data, Kaiser keeps 3 components while 90% needs 8. Which rule to use depends on the goal: a 2-D picture, compression, or the best predictions."
      ] }
  ],
  takeaways: [
    'explained_variance_ratio_ and its cumsum show how much each k keeps.',
    'PCA(n_components=0.90) picks the smallest k that keeps 90%.',
    'No single rule is right; match the rule to the goal.'
  ]
},

/* ------------------------------------------------------------------ 6 */
6: {
  title: 'Reading a PCA map and placing new data on it',
  intro: "Two components make a 2-D map of 13-dimensional data. It is a projection, a shadow, so it is worth knowing what it keeps and what it loses.",
  links: { 2: 'centroid', 3: 'map', 4: 'newpoint', 5: 'map' },
  sections: [
    { id: 'map', h: 'What the 2-D map shows, and hides',
      body: [
        "Each wine's (PC1, PC2) scores place it on the map. Points that are close on the map are usually close in the full data, because PC1 and PC2 are the two directions with the most spread.",
        "The map only shows the share `explained_variance_ratio_.sum()` of the variance: about 55% for the wines. Two wines can overlap on the map and still differ along PC3 and beyond. Always put each component's share in the axis labels, so readers know how much of the data the picture covers."
      ] },
    { id: 'newpoint', h: 'Placing a new observation',
      body: [
        "A new wine must go through **exactly the same steps** as the training data: `scaler.transform`, then `pca.transform`, using the means, standard deviations and components learned before. Never call `fit` or `fit_transform` on the new point, because that would learn a different scaling and a different rotation from one sample.",
        "Both transforms expect a 2-D table, so a single wine is a one-row DataFrame with the same column names."
      ],
      formula: ['z = (x − scaler.mean_) / scaler.scale_', 'score = (z − pca.mean_) · pca.components_ᵀ'],
      example: { code: String.raw`import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

df = pd.read_csv("wine.csv")
X = df.drop(columns="cultivar")
scaler = StandardScaler().fit(X)
pca = PCA(n_components=2).fit(scaler.transform(X))

new = X.iloc[[0]]                                  # one row, still a table
auto = pca.transform(scaler.transform(new))
z = (new.values - scaler.mean_) / scaler.scale_
manual = (z - pca.mean_) @ pca.components_.T
print("transform:", auto.round(3), "  by hand:", manual.round(3))` } },
    { id: 'centroid', h: 'Centroids and the nearest one',
      body: [
        "A **centroid** is the mean position of a group, here the average (PC1, PC2) of each cultivar, from `groupby(...).mean()`.",
        "Labelling a new point with the closest centroid's group, using straight-line (Euclidean) distance, is the **nearest-centroid** classifier. It is simple, and on a good PCA map often surprisingly accurate, because PCA has squeezed the useful spread into the axes you are measuring along."
      ],
      formula: 'distance = √((PC1 − c₁)² + (PC2 − c₂)²)',
      example: { code: String.raw`import numpy as np

centroids = np.array([[ 2.3, -1.0],
                      [ 0.0,  1.8],
                      [-2.4, -0.9]])
point = np.array([1.6, -0.4])
d = np.linalg.norm(centroids - point, axis=1)
print("distances:", d.round(2), " closest group:", d.argmin() + 1)` } }
  ],
  takeaways: [
    'A 2-D PCA map keeps only part of the variance; say how much on the axes.',
    'New data: transform with the fitted scaler and PCA, never fit again.',
    'Nearest centroid in PC space is a simple, effective classifier.'
  ]
},

/* ------------------------------------------------------------------ 7 */
7: {
  title: 'Loadings: what each component means',
  intro: "A component is only useful if you can say what it measures. The loadings, the weights in `components_`, tell you.",
  links: { 1: 'loadings', 2: 'loadings', 3: 'loadings', 4: 'orth', 5: 'biplot' },
  sections: [
    { id: 'loadings', h: 'Reading the loadings',
      body: [
        "Each row of `components_` lists the weight of every original feature in one component. Transpose it (`.T`) to get one row per feature and one column per component, which is easier to read.",
        "- A **large absolute** weight means the feature matters for that component.\n- Features with the **same sign** move together along it; opposite signs move in opposite directions.\n- Read meaning from the group: if PC1 weighs flavanoids, total phenols and OD280 heavily with one sign, PC1 is a “phenolic richness” axis.",
        "Some textbooks call loadings the eigenvector scaled by √λ (the correlation between a feature and a component). The ranking of features is the same either way."
      ],
      example: { code: String.raw`import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

df = pd.read_csv("wine.csv")
X = df.drop(columns="cultivar")
pca = PCA(n_components=2).fit(StandardScaler().fit_transform(X))
load = pd.DataFrame(pca.components_.T, index=X.columns, columns=["PC1", "PC2"])
print(load.round(2).sort_values("PC1", key=abs, ascending=False).head(6))`,
        note: "Sort by **absolute** value with `key=abs`: a weight of −0.42 matters more than +0.10." } },
    { id: 'orth', h: 'Components are perpendicular unit vectors',
      body: [
        "Each component has length 1 (it is a direction, so its size carries no information) and every pair of components is **perpendicular**: their dot product is 0. Together they form an **orthonormal** basis, which is a pure rotation of the original axes.",
        "A consequence: the scores on different components are **uncorrelated**. PCA turns correlated features into uncorrelated components."
      ],
      formula: ['‖wₖ‖ = 1', 'wₖ · wⱼ = 0  for k ≠ j'],
      example: { code: String.raw`import numpy as np
from sklearn.decomposition import PCA

rng = np.random.default_rng(4)
X = rng.normal(size=(200, 4)) @ rng.normal(size=(4, 4))
pca = PCA().fit(X)
print("lengths:", np.linalg.norm(pca.components_, axis=1).round(6))
print("W @ W.T (identity means orthonormal):\n", (pca.components_ @ pca.components_.T).round(6))
Z = pca.transform(X)
print("correlation of score columns:\n", np.corrcoef(Z, rowvar=False).round(6))` } },
    { id: 'biplot', h: 'How to read a biplot',
      body: [
        "A **biplot** draws two things on the same map: the observations as points and the features as arrows from the origin to their loadings (scaled up so they are visible).",
        "- An arrow pointing right means that feature grows along PC1.\n- A **long** arrow means the feature is well represented on these two components.\n- Arrows at a **small angle** belong to features that are positively correlated, opposite arrows to negatively correlated features, and arrows at right angles to unrelated ones.\n- Points lying in an arrow's direction have high values of that feature."
      ] }
  ],
  takeaways: [
    'Loadings = weights of each feature in a component; read size and shared signs.',
    'Components are orthonormal, so their scores are uncorrelated.',
    'In a biplot, arrow angles approximate feature correlations.'
  ]
},

/* ------------------------------------------------------------------ 8 */
8: {
  title: 'PCA inside a model, without data leakage',
  intro: "PCA is often a preprocessing step before a classifier. Done carelessly, it quietly lets test data shape the model.",
  links: { 1: 'leak', 2: 'pipeline', 3: 'tradeoff', 4: 'tradeoff' },
  sections: [
    { id: 'leak', h: 'What data leakage is',
      body: [
        "The test set stands in for **future** data the model has never seen. If anything about it shapes the model (its means, its spread, its principal directions), the test score is too optimistic. That is **data leakage**.",
        "Scaling and PCA both **learn from data**: the scaler learns means and standard deviations, and PCA learns directions. Fitting them on all 178 wines before splitting leaks test information. Split first, then fit everything on the training set only."
      ] },
    { id: 'pipeline', h: 'How a Pipeline prevents it',
      body: [
        "A `Pipeline` chains the steps. `fit(X_train, y_train)` runs `fit_transform` on each step in turn and `fit` on the final model, all on the training data. `predict` and `score` on the test set call only `transform` on the earlier steps, using what they learned from training.",
        "You get one object that is impossible to fit in the wrong order, and it works with cross-validation (Activity 10). The lab checks `n_samples_` on the fitted PCA, which shows how many rows it learned from."
      ],
      formula: 'fit:  scaler.fit_transform → pca.fit_transform → model.fit        predict:  scaler.transform → pca.transform → model.predict',
      example: { code: String.raw`import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("wine.csv")
X, y = df.drop(columns="cultivar"), df["cultivar"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

model = make_pipeline(StandardScaler(), PCA(n_components=2), LogisticRegression())
model.fit(X_tr, y_tr)
print("PCA learned from", model.named_steps["pca"].n_samples_, "rows (training set:", len(X_tr), ")")
print("test accuracy:", round(model.score(X_te, y_te), 3))`,
        note: "`make_pipeline` names each step after its class in lower case (`standardscaler`, `pca`, …). `Pipeline([(\"pca\", PCA())])` lets you choose the names." } },
    { id: 'tradeoff', h: 'Fewer components: what you gain and lose',
      body: [
        "PCA is **unsupervised**: it keeps the directions with the most variance, not the ones that best separate the classes. Usually they overlap, and 2 components classify the wines almost as well as all 13. A small but important difference can still hide in a low-variance direction and be thrown away.",
        "What you gain: fewer inputs, less noise, faster and more stable models, and a picture you can draw. Without scaling, PC1 is mostly `proline` and accuracy drops sharply, which is the lesson of Activity 2 again, now measured.",
        "When the labels should guide the reduction, **Linear Discriminant Analysis** (LDA) is the supervised alternative."
      ] }
  ],
  takeaways: [
    'Split first; fit the scaler and PCA on the training data only.',
    'A Pipeline enforces the order and plugs into cross-validation.',
    'PCA keeps variance, not class separation; check the accuracy you lose.'
  ]
},

/* ------------------------------------------------------------------ 9 */
9: {
  title: 'Compression and reconstruction',
  intro: "PCA is also a compressor. Store a few scores per image instead of 64 pixels, and rebuild an approximation when needed.",
  links: { 1: 'images', 2: 'recon', 3: 'recon', 4: 'error', 5: 'error' },
  sections: [
    { id: 'images', h: 'An image is a vector',
      body: [
        "An 8 × 8 grey-scale digit is 64 numbers; flatten it and it is a row with 64 features. Each principal component is then also 64 numbers: reshape it to 8 × 8 and you see an **eigen-digit**, a pattern of light and dark that many digits share.",
        "All pixels use the same 0–16 scale, so there is no reason to standardise. Scaling would even boost the nearly empty border pixels."
      ],
      example: { code: String.raw`import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

D = pd.read_csv("digits.csv").drop(columns="digit").values.astype(float)
pca = PCA(n_components=6).fit(D)
fig, ax = plt.subplots(1, 7, figsize=(10, 1.8))
ax[0].imshow(pca.mean_.reshape(8, 8), cmap="gray_r"); ax[0].set_title("mean")
for k in range(6):
    ax[k + 1].imshow(pca.components_[k].reshape(8, 8), cmap="RdBu"); ax[k + 1].set_title(f"PC{k + 1}")
for a in ax: a.axis("off")
plt.show()`,
        note: "Every digit is approximately the mean image plus a weighted mix of these patterns." } },
    { id: 'recon', h: 'Rebuilding with inverse_transform',
      body: [
        "Compression: `codes = pca.transform(D)` keeps k numbers per image. Reconstruction runs it backwards: multiply the codes by the components and add the mean back. `inverse_transform` does exactly that.",
        "With k = 64 the rebuild is perfect. With fewer, it is the **best possible** k-component approximation: no other k directions give a smaller squared error. The compression ratio is 64 / k."
      ],
      formula: ['codes = (D − mean_) · Wᵀ          (k numbers per image)', 'D̂ = codes · W + mean_            (inverse_transform)'],
      example: { code: String.raw`import numpy as np, pandas as pd
from sklearn.decomposition import PCA

D = pd.read_csv("digits.csv").drop(columns="digit").values.astype(float)
pca = PCA(n_components=10).fit(D)
codes = pca.transform(D)
manual = codes @ pca.components_ + pca.mean_
print("inverse_transform matches:", np.allclose(manual, pca.inverse_transform(codes)))
print("numbers per image:", D.shape[1], "→", codes.shape[1])` } },
    { id: 'error', h: 'Measuring the loss',
      body: [
        "The **mean squared error** between the original and rebuilt pixels measures what was lost. It falls as k grows and reaches 0 at k = 64.",
        "The error equals the variance in the components you **dropped**: the sum of the discarded eigenvalues, averaged per pixel. So the scree plot of Activity 5 is also a plot of how much error each extra component removes."
      ],
      formula: 'MSE per pixel = (λₖ₊₁ + … + λₚ) / p      (with ddof = 0 variances)',
      example: { code: String.raw`import numpy as np, pandas as pd
from sklearn.decomposition import PCA

D = pd.read_csv("digits.csv").drop(columns="digit").values.astype(float)
n, p = D.shape
full = PCA().fit(D)
lam = full.explained_variance_ * (n - 1) / n          # convert to ddof=0
for k in (5, 20, 40):
    pk = PCA(n_components=k).fit(D)
    mse = ((D - pk.inverse_transform(pk.transform(D))) ** 2).mean()
    print(f"k={k:2}  MSE={mse:.3f}   dropped eigenvalues / p = {lam[k:].sum() / p:.3f}")` } }
  ],
  takeaways: [
    'Compress with transform (k codes); rebuild with inverse_transform.',
    'The reconstruction error equals the variance in the dropped components.',
    'Same-unit data such as pixels does not need standardising.'
  ]
},

/* ------------------------------------------------------------------ 10 */
10: {
  title: 'Choosing k with cross-validation',
  intro: "When PCA feeds a model, the best number of components is the one that predicts best. Find it without touching the test set.",
  links: { 1: 'test', 2: 'cv', 3: 'cv', 4: 'test' },
  sections: [
    { id: 'hyper', h: 'k is a hyperparameter',
      body: [
        "A **hyperparameter** is a setting you choose rather than one the model learns from the data: the number of PCA components, the number of neighbours in KNN, and so on. Different values give different models, so you compare them on data the model did not train on.",
        "The best k for classification is often **far fewer** than the 90% rule suggests. Later components carry mostly noise, and dropping them can even improve accuracy."
      ] },
    { id: 'cv', h: 'Cross-validation and GridSearchCV',
      body: [
        "**k-fold cross-validation** splits the training set into k folds, trains on k − 1 of them and scores on the one left out, k times, then averages the scores. Every training row is used for scoring once, and the test set is never touched.",
        "`GridSearchCV` runs this for every value in a grid. With a pipeline, name the parameter `step__parameter` (two underscores): `pca__n_components`. Because the whole pipeline is refit inside each fold, the scaler and PCA never see that fold's validation rows, so there is no leakage. Afterwards it refits the best setting on the full training set (`refit=True`)."
      ],
      formula: 'CV score(k) = mean over folds of accuracy(fold)',
      example: { code: String.raw`import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV

df = pd.read_csv("digits.csv").sample(600, random_state=0)
D, y = df.drop(columns="digit").values.astype(float), df["digit"]
pipe = Pipeline([("pca", PCA()), ("knn", KNeighborsClassifier())])
grid = GridSearchCV(pipe, {"pca__n_components": [3, 10, 30]}, cv=3).fit(D, y)
for k, s in zip([3, 10, 30], grid.cv_results_["mean_test_score"]):
    print(f"k={k:2}  mean CV accuracy={s:.3f}")
print("best:", grid.best_params_)` } },
    { id: 'test', h: 'Why the test set stays locked until the end',
      body: [
        "Choosing k by its score **is** a kind of fitting. If you chose it on the test set, the test score would be the best of several tries, and therefore too optimistic. The order is: split, choose with cross-validation on the training set, then score **once** on the test set to report.",
        "For a fair comparison, run the baseline (KNN without PCA) on the same split."
      ] },
    { id: 'knn', h: 'Why PCA helps KNN',
      body: [
        "KNN classifies by distance. In many dimensions, noisy features add random amounts to every distance and blur who is really near whom; this is part of the **curse of dimensionality**. PCA keeps the high-variance structure and drops the noisiest directions, so distances become more meaningful and predictions faster."
      ] }
  ],
  takeaways: [
    'The number of components is a hyperparameter: choose it by cross-validation.',
    'Grid-search the whole pipeline with step__parameter names to avoid leakage.',
    'Score on the test set once, at the end.'
  ]
}
};
