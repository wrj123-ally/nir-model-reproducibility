"""Reproduce the Corn transfer and Glehniae Radix hold-out analyses."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

# Fix BLAS threading before importing numerical libraries.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import load_workbook
from scipy.io import loadmat
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SEED = 20261130
SIZES = (5, 10, 20, 30)
WIDTHS = (3, 5, 7, 9, 11, 13, 15)
ANALYTES = ("Moisture", "Oil", "Protein", "Starch")
CORN_URL = "https://eigenvector.com/wp-content/uploads/2019/06/corn.mat_.zip"
GLEHNIAE_URL = ("https://data.mendeley.com/public-files/datasets/vf3njn9tdd/files/"
                "97402b70-4d5d-4a98-a11f-62e1703042a5/file_downloaded")
GLEHNIAE_SHA256 = "b23288689381c5138122b98144757283194a75f98b9592e6688280c329cdb549"
RIDGE = 1e-4


def write_csv(name, header, rows):
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def corn_data():
    path = DATA / "corn-eigenvector.zip"
    if not path.exists():
        urlretrieve(CORN_URL, path)
    with ZipFile(path) as archive:
        mat = loadmat(io.BytesIO(archive.read("corn.mat")), simplify_cells=True)
    def matrix(key):
        obj = mat[key]
        return np.asarray(obj["data"], dtype=float)
    source, target, response = (matrix(k) for k in ("m5spec", "mp5spec", "propvals"))
    assert source.shape == target.shape == (80, 700) and response.shape == (80, 4)
    return source, target, response


def snv(x):
    return (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, ddof=1, keepdims=True)


def pls(x, y, n):
    return PLSRegression(n_components=n, scale=False, max_iter=500, tol=1e-8).fit(x, y)


def ks_order(x):
    """Farthest pair, followed by largest minimum distance to selected samples."""
    dist = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)
    a, b = np.unravel_index(np.argmax(np.triu(dist, 1)), dist.shape)
    order = [int(a), int(b)]
    nearest = np.minimum(dist[a], dist[b])
    while len(order) < max(SIZES):
        nearest[order] = -np.inf
        j = int(np.argmax(nearest))
        order.append(j)
        nearest = np.minimum(nearest, dist[j])
    return np.asarray(order)


def pds(target_transfer, source_transfer, target_test, width):
    """Local ridge PDS with centred windows and an unpenalised intercept."""
    result = np.empty_like(target_test)
    for j in range(target_test.shape[1]):
        half = width // 2
        window = slice(max(0, j - half), min(target_test.shape[1], j + half + 1))
        x = target_transfer[:, window]
        centre = x.mean(axis=0)
        a = x - centre
        y = source_transfer[:, j]
        y_mean = y.mean()
        gram = a.T @ a
        penalty = max(RIDGE * np.trace(gram) / gram.shape[0], 1e-15)
        coef = np.linalg.solve(gram + penalty * np.eye(gram.shape[0]), a.T @ (y - y_mean))
        result[:, j] = (target_test[:, window] - centre) @ coef + y_mean
    return result


def rmse(actual, estimate):
    return np.sqrt(np.mean((actual - estimate) ** 2))


def corn():
    source, target, y = corn_data()
    dev, test = train_test_split(np.arange(80), test_size=20, random_state=SEED)
    dev, test = np.sort(dev), np.sort(test)
    assert not set(dev) & set(test)
    selected = dev[ks_order(source[dev])]
    folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(dev))
    write_csv("corn_split.csv", ["sample_id", "role", "ks_rank", "source_cv_fold"], [
        [i + 1, "test" if i in test else "development",
         (np.flatnonzero(selected == i)[0] + 1) if i in selected else "",
         next((j + 1 for j, (_, va) in enumerate(folds) if i in dev[va]), "")]
        for i in range(80)])
    summary, predictions, cv_scores = [], [], []
    for space, transform in (("raw", lambda x: x), ("SNV", snv)):
        xs, xt = transform(source), transform(target)
        transfer = {(n, width): pds(xt[selected[:n]], xs[selected[:n]], xt[test], width)
                    for n in SIZES for width in WIDTHS}
        for j, name in enumerate(ANALYTES):
            response = y[:, j]
            errors = []
            for lv in range(1, 16):
                oof = np.empty(len(dev))
                for tr, va in folds:
                    oof[va] = pls(xs[dev[tr]], response[dev[tr]], lv).predict(xs[dev[va]]).ravel()
                errors.append(rmse(response[dev], oof))
                cv_scores.append([space, name, lv, errors[-1]])
            lv = int(np.argmin(errors)) + 1
            model = pls(xs[dev], response[dev], lv)
            scenarios = [("source", 0, 0, xs[test]), ("direct", 0, 0, xt[test])]
            scenarios.extend(("PDS", n, width, matrix) for (n, width), matrix in transfer.items())
            for mode, n, width, matrix in scenarios:
                estimate = model.predict(matrix).ravel()
                actual = response[test]
                summary.append([space, name, mode, n, width, lv, errors[lv - 1],
                                rmse(actual, estimate), float(np.mean(estimate - actual))])
                predictions.extend([space, name, mode, n, width, i + 1, val, pred]
                                   for i, val, pred in zip(test, actual, estimate))
    write_csv("corn_metrics.csv", ["space", "analyte", "condition", "transfer_n", "window", "lv",
                                  "rmsecv", "rmsep", "bias"], summary)
    write_csv("corn_predictions.csv", ["space", "analyte", "condition", "transfer_n", "window",
                                      "sample_id", "reference", "prediction"], predictions)
    write_csv("corn_cv.csv", ["space", "analyte", "lv", "rmsecv"], cv_scores)
    # Same axes within each analyte, with all window sizes shown.
    fig, axes = plt.subplots(4, 2, figsize=(9, 9.5), sharex=True, layout="constrained")
    colors = ["#286090", "#36856e", "#de7b37", "#7d458a"]
    for j, name in enumerate(ANALYTES):
        for col, space in enumerate(("raw", "SNV")):
            a = axes[j, col]
            records = [r for r in summary if r[0] == space and r[1] == name]
            a.axhline(records[0][7], color="#39404a", linestyle=":", label="Source")
            a.axhline(records[1][7], color="#a62838", linestyle="--", label="Direct")
            for n, c in zip(SIZES, colors):
                a.plot(WIDTHS, [r[7] for r in records if r[3] == n], "o-", markersize=3,
                       color=c, label=f"n = {n}")
            a.set_title(f"{name} | {space}", loc="left", fontsize=10)
            a.grid(axis="y", alpha=.2)
            if col == 0:
                a.set_ylabel("RMSEP (pp)")
        limit = max(r[7] for r in summary if r[1] == name) * 1.08
        for a in axes[j]:
            a.set_ylim(0, limit)
    for a in axes[-1]:
        a.set_xticks(WIDTHS)
        a.set_xlabel("PDS window (channels)")
    axes[0, 1].legend(frameon=False, fontsize=7, ncol=3)
    fig.savefig(RESULTS / "corn_sensitivity.png", dpi=250)
    plt.close(fig)
    return summary


def glehniae_data():
    path = DATA / "glehniae.xlsx"
    if not path.exists():
        urlretrieve(GLEHNIAE_URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != GLEHNIAE_SHA256:
        raise ValueError("Glehniae workbook does not match Mendeley Data V1")
    wb = load_workbook(path, read_only=True, data_only=True, keep_links=False)
    groups, axes, ids = [], [], []
    for sheet, offset, tag in (("Glehniae Radix Raw spectra", 0, "GR"),
                               ("Counterfeit sample raw spectra", 1, "CV")):
        rows = list(wb[sheet].iter_rows(values_only=True))
        axis = np.asarray(rows[1][offset:offset + 1501], dtype=float)
        spec = []
        for row_number, row in enumerate(rows[2:], 3):
            vals = row[offset:offset + 1501]
            if len(vals) == 1501 and all(isinstance(v, (int, float)) for v in vals):
                spec.append(vals)
                ids.append(f"{tag}-row{row_number}")
        groups.append(np.asarray(spec, dtype=float))
        axes.append(axis)
    wb.close()
    assert len(groups[0]) == 91 and len(groups[1]) == 60 and np.array_equal(*axes)
    wave = axes[0][::-1]
    assert np.allclose(np.diff(wave), 4)
    return wave, np.vstack(groups)[:, ::-1], np.repeat([1, 0], [91, 60]), np.asarray(ids)


def glehniae():
    wave, raw, y, ids = glehniae_data()
    groups = {}
    for i, spectrum in enumerate(raw):
        groups.setdefault(spectrum.tobytes(), []).append(i)
    keep, excluded = [], []
    for group in groups.values():
        member_ids = "|".join(ids[group])
        if len(set(y[group])) > 1:
            excluded.extend([ids[i], "", y[i], "conflicting_class", member_ids] for i in group)
        else:
            keep.append(group[0])
            excluded.extend([ids[i], ids[group[0]], y[i], "same_class_duplicate", member_ids] for i in group[1:])
    write_csv("glehniae_exact_duplicates.csv",
              ["excluded_id", "retained_id", "class", "reason", "matched_ids"], excluded)
    raw, y, ids = raw[keep], y[keep], ids[keep]
    x = savgol_filter(snv(raw), window_length=11, polyorder=2, deriv=1, delta=4, axis=1, mode="interp")
    test_count = int(np.floor(.30 * len(y) + .5))
    dev, test = train_test_split(np.arange(len(y)), test_size=test_count, stratify=y, random_state=SEED)
    dev, test = np.sort(dev), np.sort(test)
    assert not set(map(tuple, raw[dev])) & set(map(tuple, raw[test]))
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(x[dev], y[dev]))
    write_csv("glehniae_split.csv", ["sample_id", "class_1_is_glehniae", "role", "development_cv_fold"],
              [[ids[i], y[i], "test" if i in test else "development",
                next((j + 1 for j, (_, va) in enumerate(folds) if i in dev[va]), "")]
               for i in range(len(y))])
    scores = []
    for lv in range(1, 11):
        oof = np.empty(len(dev))
        for tr, va in folds:
            oof[va] = pls(x[dev[tr]], y[dev[tr]], lv).predict(x[dev[va]]).ravel()
        scores.append(balanced_accuracy_score(y[dev], oof >= .5))
    lv = int(np.argmax(scores)) + 1
    estimate = pls(x[dev], y[dev], lv).predict(x[test]).ravel()
    prediction = (estimate >= .5).astype(int)
    cm = confusion_matrix(y[test], prediction, labels=[0, 1])
    write_csv("glehniae_predictions.csv", ["sample_id", "reference", "score", "prediction"],
              zip(ids[test], y[test], estimate, prediction))
    write_csv("glehniae_cv.csv", ["lv", "balanced_accuracy"], enumerate(scores, 1))
    labels = ("Adulterant", "Glehniae Radix")
    colors = ("#c06b44", "#286090")
    fig, ax = plt.subplots(2, 2, figsize=(8, 5.7), layout="constrained")
    for k in (0, 1):
        a = x[dev[y[dev] == k]]
        ax[0, 0].plot(wave, a.mean(axis=0), color=colors[k], label=labels[k])
    ax[0, 0].set(xlabel="Wavenumber (cm⁻¹)", ylabel="First derivative", title="(a) Processed development spectra")
    ax[0, 0].set_xticks([4000, 5000, 6000, 7000, 8000, 9000, 10000])
    ax[0, 0].legend(frameon=False, fontsize=7)
    pca = PCA(n_components=2, svd_solver="full")
    xy = pca.fit_transform(x[dev])
    for k in (0, 1):
        q = xy[y[dev] == k]
        ax[0, 1].scatter(*q.T, s=11, alpha=.7, color=colors[k])
    ax[0, 1].set(xlabel="PC1", ylabel="PC2", title="(b) Development-set PCA")
    ax[1, 0].plot(range(1, 11), scores, "o-", color="#286090")
    ax[1, 0].axvline(lv, color="#a62838", linestyle="--")
    ax[1, 0].set(xlabel="PLS latent variables", ylabel="CV balanced accuracy", title="(c) Development-set CV")
    ax[1, 0].set_xticks(range(1, 11))
    ax[1, 0].set_ylim(max(0, min(scores) - .03), 1.02)
    ax[1, 1].imshow(cm, cmap="Blues")
    for (i, j), n in np.ndenumerate(cm):
        ax[1, 1].text(j, i, str(n), ha="center", va="center",
                      color="white" if n > cm.max() / 2 else "black")
    ax[1, 1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=labels, yticklabels=labels,
                 xlabel="Prediction", ylabel="Reference", title="(d) internal hold-out")
    fig.savefig(RESULTS / "glehniae_holdout.png", dpi=250)
    plt.close(fig)
    return {"lv": lv, "input_rows": len(keep) + len(excluded), "exact_duplicate_rows_excluded": len(excluded),
            "conflicting_rows_excluded": sum(r[3] == "conflicting_class" for r in excluded),
            "unique_by_class_0_then_1": np.bincount(y).tolist(),
            "development_count": len(dev), "holdout_count": len(test),
            "matrix_adulterant_then_glehniae": cm.tolist(),
            "accuracy": float(np.mean(y[test] == prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(y[test], prediction))}


def main():
    DATA.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    corn()
    result = glehniae()
    result["data_sha256"] = {
        f: hashlib.sha256((DATA / f).read_bytes()).hexdigest()
        for f in ("corn-eigenvector.zip", "glehniae.xlsx")}
    (RESULTS / "run_metadata.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

