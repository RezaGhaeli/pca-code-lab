/*
   Lab settings: everything that makes this lab yours. The engine (app.js, checker.js) reads
   these values; the activities themselves live in activities.js.
   Image paths are relative to index.html. Any image can be null: the app then draws a
   coloured banner instead.
*/
const LAB = {
  title: 'PCA Code Lab: Principal Component Analysis',                    // big title on the home page and in the browser tab
  brand: 'PCA Lab',                    // short name beside the logo in the top bar, e.g. "Code Lab"
  kicker: 'Machine Learning · Principal component analysis',                  // small line above the title, e.g. "CSIS 1280 · Modules 1 to 6"
  scope: 'the PCA activities',                    // used in sentences, e.g. "Modules 1–6"
  lead: 'Ten short Python activities on principal component analysis: scaling, covariance, eigenvectors, explained variance, loadings, pipelines, and image compression. Write the code, run it in your browser, submit it, and see exactly what to fix.',                      // one or two sentences under the title
  footer: 'Machine Learning · Principal Component Analysis (PCA)',                  // footer text, e.g. "CSIS 1280 · Web Design"
  storageKey: 'codeLab.pca-code-lab-principal-component-analysis.v1',         // unique per lab, so two labs never share progress
  author: { name: 'Reza Ghaeli', url: 'https://github.com/RezaGhaeli' },                          // credit, e.g. { name: 'Reza Ghaeli', url: 'https://github.com/RezaGhaeli' }: home byline, footer, printed results

  logo: null,                            // e.g. 'img/logo.png' (wide logo for the dark top bar)
  heroArt: 'img/hero.png',                         // e.g. 'img/hero.png' (wide picture on the home page)
  heroAlt: 'A cloud of wines projected onto its first two principal components, three cultivars in three colours, with the PC1 and PC2 axes drawn as arrows',
  summaryArt: 'img/summary.png',                      // picture on the final results page
  how: [                                 // the four "How it works" cards; img may be null
    { img: null, title: 'Read the task', text: 'Each activity tells a short story from the wine lab or the post office and names the exact variables to create.' },
    { img: null, title: 'Write the code', text: 'You write lab.py. Code from earlier activities can be given at the top.' },
    { img: null, title: 'Run and submit', text: 'Press Run to see your output and charts, and compare them with the goal output. Then submit.' },
    { img: null, title: 'Learn from the report', text: 'See each mistake, why it matters, the proper code, and your score.' }
  ],
  guide: null,                           // e.g. 'guide/Student_Guide.pdf' adds a "Student guide" button

  files: { py: 'lab.py' },   // names on the editor tabs and in <link>/<script src>
  jsx: false,                            // true: compile the JS file from JSX with Babel (React labs); see the React section of the authoring guide
  express: false,                        // true: the JS file is an Express server (server.js) run in the browser; see "Express labs" in the authoring guide
  apiTester: false,                      // Express labs: true adds a method menu (GET/POST/PUT/PATCH/DELETE), a JSON body box and a Send button to the mini browser (REST API labs)
  mongo: null,                           // Express labs with MongoDB: { env: { MONGODB_URI: '…' }, seed: { movies: [ {...} ] } } (see the authoring guide)
  console: false,                        // true: a console lab (console.log, prompt, loops; no page to look at): the preview shows the program's console,
                                         // prompt() is answered from each activity's `answers` (a box students can edit), and endless loops are stopped.
                                         // false: student code runs exactly as in a browser. See "Console programs" in the authoring guide
  readySelector: null,                   // grading waits until this element has children (default '#root' when jsx is true)

  python: true,                    // true: students write Python (lab.py) run by Pyodide; set files to { py: 'lab.py' }
  theory: true,                    // true: load js/theory.js, optional “Learn the theory” pages (not graded) for the activities
  pyPackages: ['numpy', 'pandas', 'scikit-learn'],   // loaded when Python starts (matplotlib loads on first import)
  pyData: ['data/wine.csv', 'data/digits.csv'],                            // data files students read by name, e.g. ['data/diabetes.csv'] → pd.read_csv('diabetes.csv')
  /* Check helpers for this lab (run once when Python starts): L.wine(), L.WX(), L.Xs(), L.eig(), L.digits(), L.same_cols(). */
  pyPrelude: String.raw`
_L._cache = {}
def _wine():
    if "wine" not in _L._cache: _L._cache["wine"] = _pd.read_csv("wine.csv")
    return _L._cache["wine"].copy()
def _WX(): return _wine().drop(columns="cultivar")
def _Xs():
    from sklearn.preprocessing import StandardScaler
    if "Xs" not in _L._cache: _L._cache["Xs"] = StandardScaler().fit_transform(_WX())
    return _L._cache["Xs"].copy()
def _eig():
    # eigenvalues (largest first) and eigenvectors (columns) of the covariance of the standardised wines
    if "eig" not in _L._cache:
        v, V = _np.linalg.eigh(_np.cov(_Xs(), rowvar=False))
        o = _np.argsort(v)[::-1]
        _L._cache["eig"] = (v[o], V[:, o])
    v, V = _L._cache["eig"]
    return v.copy(), V.copy()
def _digits():
    if "digits" not in _L._cache:
        d = _pd.read_csv("digits.csv")
        _L._cache["digits"] = (d.drop(columns="digit").values.astype(float), d["digit"].values)
    D, l = _L._cache["digits"]
    return D.copy(), l.copy()
def _same_cols(a, b, tol=1e-6):
    # True when a and b are equal column by column, allowing each column to be flipped in sign
    try:
        a = _np.asarray(a, float); b = _np.asarray(b, float)
        if a.shape != b.shape: return False
        if a.ndim == 1: a, b = a[:, None], b[:, None]
        for j in range(a.shape[1]):
            s = 1.0 if _np.dot(a[:, j], b[:, j]) >= 0 else -1.0
            if not _np.allclose(a[:, j], s * b[:, j], atol=tol, rtol=1e-5): return False
        return True
    except Exception:
        return False
_L.wine, _L.WX, _L.Xs, _L.eig, _L.digits, _L.same_cols = _wine, _WX, _Xs, _eig, _digits, _same_cols
`,
  pyTimeout: 90000,                      // stop a run after this many milliseconds

  /* Exam mode (null = a practice lab). A timed, one-sitting exam: students enter name + id and start a timer;
     all activities ("sections") are open; nothing is graded or shown until they finish (or time runs out);
     then they download a Word report (.docx) carrying their code, which grade.html re-grades in bulk.
     Keep solutions OUT of activities.js in an exam: see "Exams" in references/authoring-activities.md. e.g.
     { minutes: 40, idLabel: 'Student number', accessCode: null, review: false, rules: ['Work alone.', …] } */
  exam: null,

  chromeOnly: false,                     // true: the lab opens only in Google Chrome (other browsers see a 'please use Chrome' page)
  attempts: null,                        // practice labs: e.g. { max: 3, penalty: 10 } = 3 attempts per activity, attempt k worth (100 - 10k)% of its points, best attempt counts
  passMark: 80,                          // "redo anything below this" advice on the results page
  desktopWidth: 960,                     // width of the hidden grading frame for desktop checks
  phoneWidth: 400                        // width used for csN()/rectN() checks and the Phone preview
};
