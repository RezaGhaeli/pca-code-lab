/* Typical student mistakes: each must lose points (run by verify_lab.js). f = { py } of the proper code. */
const swap = (a, b) => f => {
  const i = f.py.lastIndexOf(a);            // the student's part comes last, after the given code
  if (i < 0) throw new Error('mistake text not found: ' + a);
  return { ...f, py: f.py.slice(0, i) + b + f.py.slice(i + a.length) };
};

const MISTAKES = {
  1: [
    ['cultivar left in X', swap('X = df.drop(columns="cultivar")', 'X = df')],
    ['flavanoids not dropped (r = 1 with itself)', swap('partner = corr["flavanoids"].drop("flavanoids").abs().idxmax()', 'partner = corr["flavanoids"].abs().idxmax()')],
    ['every pair counted twice, plus the diagonal', swap('n_strong = int(np.triu(np.abs(corr.values) > 0.6, k=1).sum())', 'n_strong = int((np.abs(corr.values) > 0.6).sum())')]
  ],
  2: [
    ['MinMaxScaler instead of StandardScaler', swap('scaler = StandardScaler()\nX_s', 'from sklearn.preprocessing import MinMaxScaler\nscaler = MinMaxScaler()\nX_s')],
    ['scaled share computed on raw X', swap('scaled_pc1 = PCA().fit(X_s)', 'scaled_pc1 = PCA().fit(X)')],
    ['spread upside down', swap('spread = variances.max() / variances.min()', 'spread = variances.min() / variances.max()')]
  ],
  3: [
    ['np.cov without rowvar=False', swap('C = np.cov(X_s, rowvar=False)', 'C = np.cov(X_s)')],
    ['rows of eigvecs reordered', swap('eigvecs = eigvecs[:, order]', 'eigvecs = eigvecs[order]')],
    ['not sorted (ascending)', swap('order = np.argsort(eigvals)[::-1]', 'order = np.argsort(eigvals)')]
  ],
  4: [
    ['projected the raw X', swap('scores = X_s @ W', 'scores = X.values @ W')],
    ['first two rows instead of columns', swap('W = eigvecs[:, :2]', 'W = eigvecs[:2].T')],
    ['variance with ddof=0', swap('var_pc1 = scores[:, 0].var(ddof=1)', 'var_pc1 = scores[:, 0].var()')]
  ],
  5: [
    ['argmax without + 1', swap('n_90 = int(np.argmax(cum >= 0.90)) + 1', 'n_90 = int(np.argmax(cum >= 0.90))')],
    ['threshold on evr, not cum', swap('n_90 = int(np.argmax(cum >= 0.90)) + 1', 'n_90 = int(np.argmax(evr <= 0.10)) + 1')],
    ['PCA fitted on raw X', swap('pca_all = PCA().fit(X_s)', 'pca_all = PCA().fit(X)')]
  ],
  6: [
    ['new wine not scaled', swap('new_point = pca.transform(scaler.transform(new_wine))', 'new_point = pca.transform(new_wine.values)')],
    ['explained_variance_ instead of the ratio', swap('kept = pca.explained_variance_ratio_.sum()', 'kept = pca.explained_variance_.sum()')],
    ['new wine refitted (fit_transform)', swap('new_point = pca.transform(scaler.transform(new_wine))', 'new_point = pca.transform(StandardScaler().fit_transform(new_wine))')]
  ],
  7: [
    ['ranked without abs()', swap('top5_pc1 = loadings["PC1"].abs().sort_values(ascending=False)', 'top5_pc1 = loadings["PC1"].sort_values(ascending=False)')],
    ['norms over the wrong axis', swap('norms = np.linalg.norm(pca.components_, axis=1)', 'norms = np.linalg.norm(pca.components_, axis=0)')],
    ['smallest loadings (ascending sort)', swap('top5_pc1 = loadings["PC1"].abs().sort_values(ascending=False)', 'top5_pc1 = loadings["PC1"].abs().sort_values()')]
  ],
  8: [
    ['model fitted on all the wines (leak)', swap('model.fit(X_train, y_train)', 'model.fit(X, y)')],
    ['no scaler in the PCA pipeline', swap('model = make_pipeline(StandardScaler(), PCA(n_components=2), LogisticRegression(max_iter=1000))', 'model = make_pipeline(PCA(n_components=2), LogisticRegression(max_iter=1000))')],
    ['accuracy measured on the training set', swap('acc_pca2 = model.score(X_test, y_test)', 'acc_pca2 = model.score(X_train, y_train)')]
  ],
  9: [
    ['mean absolute error instead of squared', swap('err20 = np.mean((D - D_back) ** 2)', 'err20 = np.mean(np.abs(D - D_back))')],
    ['ratio upside down', swap('ratio = D.shape[1] / codes.shape[1]', 'ratio = codes.shape[1] / D.shape[1]')],
    ['95% instead of 90%', swap('n_for_90 = PCA(n_components=0.90)', 'n_for_90 = PCA(n_components=0.95)')]
  ],
  10: [
    ['grid search fitted on all the images', swap('grid.fit(D_train, l_train)', 'grid.fit(D, labels)')],
    ['cross-validation score reported as the test score', swap('test_acc = grid.score(D_test, l_test)', 'test_acc = grid.best_score_')],
    ['plain KNN trained on all the images', swap('acc_raw = KNeighborsClassifier().fit(D_train, l_train)', 'acc_raw = KNeighborsClassifier().fit(D, labels)')]
  ]
};
