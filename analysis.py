"""Rebuild aggregate results. Supply the two original CSV files as arguments."""

import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import json
import sys
import numpy as np
import pandas as pd
import statsmodels.formula.api as sm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

A = "danceability energy loudness speechiness acousticness instrumentalness liveness valence tempo duration_min".split()
CATS = ["key", "mode", "time_signature"]


def split(frame):
    artist = frame.artists.str.split(";").str[0]
    a, b = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(
            frame, groups=artist
        )
    )
    assert set(artist.iloc[a]).isdisjoint(artist.iloc[b])
    return a, b


def prepare(path):
    raw = pd.read_csv(path)
    d = raw.dropna(subset=["artists", "track_name", "album_name"]).sample(
        frac=1, random_state=42
    )
    d["popularity"] = d.groupby("track_id").popularity.transform("max")
    unique = d.drop_duplicates("track_id")
    songs = (
        unique.sort_values("popularity", ascending=False)
        .drop_duplicates(["track_name", "artists"])
        .copy()
    )
    songs["duration_min"] = songs.duration_ms / 60000
    songs["explicit"] = songs.explicit.astype(int)
    return songs, [len(raw), len(d), len(unique), len(songs)]


def regression(d, a, b, extra):
    cols = A + CATS + ["track_genre"] + extra
    x = pd.get_dummies(d[cols], columns=CATS + ["track_genre"], dtype=float)
    model = LinearRegression().fit(x.iloc[a], d.popularity.iloc[a])
    return round(model.score(x.iloc[b], d.popularity.iloc[b]), 3)


def cross_platform(d, path):
    meta = ["Views", "Likes", "Comments"]
    u = pd.read_csv(path, usecols=["Uri"] + meta)
    u["track_id"] = u.Uri.str.split(":").str[-1]
    u = u.sort_values("Views", ascending=False, kind="stable").drop_duplicates(
        "track_id"
    )
    m = d.merge(u, on="track_id").dropna(subset=meta)
    m[meta] = np.log1p(m[meta])
    a, b = split(m)
    return [len(m), len(b), regression(m, a, b, []), regression(m, a, b, meta)]


def evaluate(x, y, a, b, model):
    model.fit(x.iloc[a], y[a])
    prob = model.predict_proba(x.iloc[b])[:, 1]
    pred = prob >= 0.5
    truth = y[b]
    fpr, tpr, _ = roc_curve(truth, prob)
    # Sample only for drawing. AUC uses every score.
    curve = np.interp(np.linspace(0, 1, 101), fpr, tpr)
    return dict(
        metrics=[
            round(v, 3)
            for v in (
                roc_auc_score(truth, prob),
                precision_score(truth, pred),
                recall_score(truth, pred),
                f1_score(truth, pred),
            )
        ],
        matrix=confusion_matrix(truth, pred).tolist(),
        curve=curve.round(4).tolist(),
    )


def classifiers(d, a, b):
    y = (d.popularity >= d.popularity.iloc[a].quantile(0.75)).to_numpy()
    x = d[A + CATS].copy()
    results = []
    for level in range(3):
        if level == 1:
            x["genre"] = d.track_genre.astype("category").cat.codes
        if level == 2:
            x["explicit"] = d.explicit
        model = HistGradientBoostingClassifier(
            max_iter=400,
            learning_rate=0.05,
            class_weight="balanced",
            categorical_features=[k == "genre" for k in x.columns],
            random_state=0,
        )
        results.append(evaluate(x, y, a, b, model))
    for extra in ([], ["explicit"]):
        x = pd.get_dummies(
            d[A + CATS + ["track_genre"] + extra],
            columns=CATS + ["track_genre"],
            dtype=float,
        )
        model = make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000)
        )
        results.append(evaluate(x, y, a, b, model))
    return results


def main():
    d, counts = prepare(sys.argv[1])
    a, b = split(d)
    # Match the course study's global SD for reporting coefficients.
    d[A] = (d[A] - d[A].mean()) / d[A].std()
    data = dict(counts=counts, split=[len(a), len(b)], features=A)
    data["youtube"] = cross_platform(d, sys.argv[2])
    data["hist"] = np.histogram(d.popularity, bins=[*range(0, 100, 10), 101])[
        0
    ].tolist()
    data["corr"] = d[A + ["popularity"]].corr().round(3).values.tolist()
    data["genres"] = {}
    formula = "popularity ~ " + " + ".join(A + ["C(" + k + ")" for k in CATS])
    for label, g in d.iloc[a].groupby("track_genre"):
        fit = sm.ols(formula, g).fit(cov_type="HC3")
        data["genres"][label] = [
            len(g),
            round(g.popularity.mean(), 2),
            fit.params[A].round(2).tolist(),
        ]
    data["models"] = classifiers(d, a, b)
    print(json.dumps(data, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
