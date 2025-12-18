from __future__ import annotations

from collections import defaultdict, OrderedDict
from pathlib import Path
from typing import Iterable, Mapping


def accuracy(y: Iterable[int], yhat: Iterable[int]) -> float:
    y_list = list(y)
    yhat_list = list(yhat)
    ok = sum(1 for yy, pp in zip(y_list, yhat_list) if yy == pp)
    return ok / len(y_list) if y_list else 0.0


def class_counts(y: Iterable[int], K: int) -> list[int]:
    counts = [0] * K
    for v in y:
        if 0 <= v < K:
            counts[v] += 1
    return counts


def per_class_hit_rate(y: Iterable[int], yhat: Iterable[int], K: int) -> list[float]:
    y_list = list(y)
    yhat_list = list(yhat)
    tot = [0] * K
    hit = [0] * K
    for yy, pp in zip(y_list, yhat_list):
        if 0 <= yy < K:
            tot[yy] += 1
            if yy == pp:
                hit[yy] += 1
    res: list[float] = []
    for k in range(K):
        res.append(float("nan") if tot[k] == 0 else hit[k] / tot[k])
    return res


def accuracy_on_labels(y, yhat, labels) -> tuple[float, int]:
    label_set = set(labels)
    n = 0
    ok = 0
    for yy, pp in zip(y, yhat):
        if yy in label_set:
            n += 1
            if yy == pp:
                ok += 1
    acc = float("nan") if n == 0 else ok / n
    return acc, n


def accuracy_by_ticker(
    tickers: Iterable[str], y: Iterable[int], yhat: Iterable[int]
) -> "OrderedDict[str, float]":
    tick_list = list(tickers)
    y_list = list(y)
    yhat_list = list(yhat)
    agg: dict[str, list[int]] = OrderedDict()
    for t, yy, pp in zip(tick_list, y_list, yhat_list):
        if t not in agg:
            agg[t] = [0, 0]  # ok, total
        if yy == pp:
            agg[t][0] += 1
        agg[t][1] += 1

    out: "OrderedDict[str, float]" = OrderedDict()
    for t, (ok, tot) in agg.items():
        out[t] = float("nan") if tot == 0 else ok / tot
    return out


def save_predictions(
    path: Path,
    dates: Iterable[str],
    tickers: Iterable[str],
    y: Iterable[int],
    yhat: Iterable[int],
) -> None:
    path = Path(path)
    dates_list = list(dates)
    tick_list = list(tickers)
    y_list = list(y)
    yhat_list = list(yhat)
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write("date,ticker,true_label,pred_label,correct\n")
        for d, t, yy, pp in zip(dates_list, tick_list, y_list, yhat_list):
            ok = yy == pp
            f.write(f"{d},{t},{yy},{pp},{ok}\n")


def save_predictions_simple(path: Path, y, yhat) -> None:
    path = Path(path)
    y_list = list(y)
    yhat_list = list(yhat)
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write("index,true_label,pred_label,correct\n")
        for i, (yy, pp) in enumerate(zip(y_list, yhat_list)):
            ok = yy == pp
            f.write(f"{i},{yy},{pp},{ok}\n")


def fmt_pct(v: float) -> str:
    if v != v:  # NaN check
        return "n/a"
    return f"{100.0 * v:.1f}%"


def confusion(y, yhat, K: int):
    y_list = list(y)
    yhat_list = list(yhat)
    cm = [[0] * K for _ in range(K)]
    for yy, pp in zip(y_list, yhat_list):
        if 0 <= yy < K and 0 <= pp < K:
            cm[yy][pp] += 1
    return cm


def print_confusion(cm) -> None:
    K = len(cm)
    if K == 5:
        names = [
            "0=Strong Down",
            "1=Down",
            "2=No Change",
            "3=Up",
            "4=Strong Up",
        ]
    elif K == 3:
        names = [
            "0=setosa",
            "1=versicolor",
            "2=virginica",
        ]
    else:
        names = [str(i) for i in range(K)]

    print("Confusion Matrix (rows=true, cols=pred):")
    print(f"{'True\\Pred':<14}", end="")
    for j in range(K):
        print(f"{names[j]:>12}", end="")
    print()

    for i in range(K):
        print(f"{names[i]:<14}", end="")
        for j in range(K):
            print(f"{cm[i][j]:>12}", end="")
        print()


def macro_f1(y, yhat, K: int) -> float:
    cm = confusion(y, yhat, K)
    sum_f1 = 0.0
    count = 0
    for k in range(K):
        tp = cm[k][k]
        fp = 0
        fn = 0
        for j in range(K):
            if j != k:
                fp += cm[j][k]
                fn += cm[k][j]
        prec = 0.0 if (tp + fp == 0) else tp / (tp + fp)
        rec = 0.0 if (tp + fn == 0) else tp / (tp + fn)
        f1 = 0.0 if (prec + rec == 0) else 2 * prec * rec / (prec + rec)
        sum_f1 += f1
        count += 1
    return sum_f1 / max(1, count)


