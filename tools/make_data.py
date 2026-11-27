"""Writes the lab's two data files from the public UCI datasets bundled with scikit-learn.
usage: python tools/make_data.py   (from the lab folder)
- data/wine.csv:   178 wines, 13 chemical measurements, cultivar 1-3 (UCI Wine, CC BY 4.0)
- data/digits.csv: 1797 handwritten digits as 8x8 images, pixels p0..p63 (0-16), digit 0-9 (UCI Optical Recognition of Handwritten Digits, CC BY 4.0)
"""
import os
import pandas as pd
from sklearn.datasets import load_wine, load_digits

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)

w = load_wine(as_frame=True)
wine = w.data.rename(columns={"od280/od315_of_diluted_wines": "od280_od315"})
wine["cultivar"] = w.target + 1
wine.to_csv(os.path.join(HERE, "data", "wine.csv"), index=False, float_format="%.4g")

d = load_digits()
digits = pd.DataFrame(d.data.astype(int), columns=["p%d" % i for i in range(64)])
digits["digit"] = d.target
digits.to_csv(os.path.join(HERE, "data", "digits.csv"), index=False)
print(wine.shape, digits.shape)
