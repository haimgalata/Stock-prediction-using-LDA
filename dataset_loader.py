from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional
import random


@dataclass
class Dataset:
    X_train: list[list[float]]
    y_train: list[int]
    X_test: list[list[float]]
    y_test: list[int]
    dates_test: Optional[list[str]] = None
    tickers_test: Optional[list[str]] = None


class DatasetLoader:
    """Port of the Java DatasetLoader to Python."""

    DATE_FMT = "%Y-%m-%d"  # ISO_LOCAL_DATE

    def load_folder(
        self,
        folder: str,
        epsilon_pct: float,
        big_move_pct: float,
        use_log_volume: bool,
        add_derived: bool,
    ) -> Dataset:
        root = Path(folder)
        if not root.is_dir():
            raise ValueError(f"Folder not found: {folder}")

        Xtr_all: list[list[float]] = []
        ytr_all: list[int] = []
        Xte_all: list[list[float]] = []
        yte_all: list[int] = []
        dates_te_all: list[str] = []
        tickers_te_all: list[str] = []

        for p in root.iterdir():
            if p.is_file() and p.name.lower().endswith(".csv"):
                ticker = self._file_base_name(p.name)
                td = self._load_single_csv(
                    p,
                    ticker,
                    epsilon_pct=epsilon_pct,
                    big_move_pct=big_move_pct,
                    use_log_volume=use_log_volume,
                    add_derived=add_derived,
                )

                n = len(td.rows)
                if n < 10:
                    continue
                split = max(1, int(math.floor(n * 0.7)))
                d = len(td.rows[0].x)

                # mean on train
                mean = [0.0] * d
                for i in range(split):
                    x = td.rows[i].x
                    for j in range(d):
                        mean[j] += x[j]
                for j in range(d):
                    mean[j] /= split

                # std on train
                std = [0.0] * d
                for i in range(split):
                    x = td.rows[i].x
                    for j in range(d):
                        v = x[j] - mean[j]
                        std[j] += v * v
                for j in range(d):
                    std[j] = math.sqrt(std[j] / max(1, split - 1) + 1e-12)

                # apply standardization to all rows
                for i in range(n):
                    x = td.rows[i].x
                    for j in range(d):
                        x[j] = (x[j] - mean[j]) / std[j]

                # append to global dataset
                for i in range(split):
                    r = td.rows[i]
                    Xtr_all.append(r.x)
                    ytr_all.append(r.y)
                for i in range(split, n):
                    r = td.rows[i]
                    Xte_all.append(r.x)
                    yte_all.append(r.y)
                    dates_te_all.append(r.date)
                    tickers_te_all.append(r.ticker)

        if not Xtr_all or not Xte_all:
            raise RuntimeError(
                "לא נמצאו נתוני אימון/בדיקה. בדקי את התיקייה והקבצים."
            )

        return Dataset(
            X_train=Xtr_all,
            y_train=ytr_all,
            X_test=Xte_all,
            y_test=yte_all,
            dates_test=dates_te_all,
            tickers_test=tickers_te_all,
        )

    # ===== per-ticker loading =====

    @dataclass
    class _Row:
        date: str
        ticker: str
        x: list[float]
        y: int

    @dataclass
    class _PerTickerData:
        rows: List["_Row"]

    def _load_single_csv(
        self,
        csv_path: Path,
        ticker: str,
        epsilon_pct: float,
        big_move_pct: float,
        use_log_volume: bool,
        add_derived: bool,
    ) -> "_PerTickerData":
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            rows = list(reader)

        if not rows:
            raise ValueError(f"Empty CSV: {csv_path}")

        header = [h.strip().lower() for h in rows[0]]
        idx = {name: i for i, name in enumerate(header)}

        def need(key: str) -> int:
            if key not in idx:
                raise ValueError(f"Column missing: {key}")
            return idx[key]

        i_date = need("date")
        i_open = need("open_price")
        i_high = need("high_price")
        i_low = need("low_price")
        i_close = need("close_price")
        i_tgt = need("target_close")
        i_vol = idx.get("volume")

        all_rows: list[DatasetLoader._Row] = []

        for line in rows[1:]:
            if not line or all(not cell.strip() for cell in line):
                continue
            if len(line) < len(header):
                continue

            date_str = line[i_date].strip()
            try:
                datetime.strptime(date_str, self.DATE_FMT)
            except Exception:
                continue

            def parse_d(s: str) -> Optional[float]:
                s = (s or "").strip()
                if not s:
                    return None
                try:
                    return float(s)
                except Exception:
                    return None

            open_p = parse_d(line[i_open])
            high = parse_d(line[i_high])
            low = parse_d(line[i_low])
            close = parse_d(line[i_close])
            tgt = parse_d(line[i_tgt])
            if None in (open_p, high, low, close, tgt):
                continue
            assert open_p is not None and high is not None and low is not None and close is not None and tgt is not None
            if open_p <= 0 or high <= 0 or low <= 0 or close <= 0:
                continue

            feats: list[float] = []
            open_rel = (open_p - close) / close
            high_rel = (high - close) / close
            low_rel = (low - close) / close
            feats.append(open_rel)
            feats.append(high_rel)
            feats.append(low_rel)

            if use_log_volume and i_vol is not None:
                vol = parse_d(line[i_vol])
                if vol is not None and vol > 0:
                    feats.append(math.log1p(vol))

            if add_derived:
                range_pct = (high - low) / close
                intra_ret = (close - open_p) / open_p
                feats.append(range_pct)
                feats.append(intra_ret)

            ret_pct = (tgt - close) / close * 100.0
            y = self.map_to_five_classes(ret_pct, epsilon_pct, big_move_pct)

            all_rows.append(
                DatasetLoader._Row(
                    date=date_str,
                    ticker=ticker,
                    x=feats,
                    y=y,
                )
            )

        # sort by date
        all_rows.sort(key=lambda r: datetime.strptime(r.date, self.DATE_FMT))
        return DatasetLoader._PerTickerData(rows=all_rows)

    # ===== helpers =====

    @staticmethod
    def _file_base_name(name: str) -> str:
        dot = name.rfind(".")
        return name[:dot] if dot > 0 else name

    @staticmethod
    def map_to_five_classes(ret_pct: float, epsilon: float, big_move: float) -> int:
        if ret_pct <= -big_move:
            return 0
        if ret_pct <= -epsilon:
            return 1
        if ret_pct < +epsilon:
            return 2
        if ret_pct < +big_move:
            return 3
        return 4

    # ===== IRIS loader =====

    def load_iris(self, csv_path: str, train_ratio: float, seed: int) -> Dataset:
        feats: list[list[float]] = []
        labs: list[int] = []

        path = Path(csv_path)
        with path.open("r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue

                delim = ";" if ";" in line else ","
                raw = line.split(delim)
                p = [cell.strip() for cell in raw]

                if len(p) < 5:
                    continue

                # header detection: skip if first cell is not numeric
                try:
                    float(p[0])
                except Exception:
                    continue

                try:
                    x = [float(p[i]) for i in range(4)]
                except Exception:
                    continue

                label = p[4].strip().replace('"', "").lower()
                if label.startswith("iris-"):
                    label = label[len("iris-") :]

                if label == "setosa":
                    y = 0
                elif label == "versicolor":
                    y = 1
                elif label == "virginica":
                    y = 2
                else:
                    continue

                feats.append(x)
                labs.append(y)

        n = len(feats)
        d = 4
        if n == 0:
            raise RuntimeError(f"No Iris rows parsed from: {csv_path}")

        idx = list(range(n))
        rnd = random.Random(seed)
        for i in range(n - 1, 0, -1):
            j = rnd.randint(0, i)
            idx[i], idx[j] = idx[j], idx[i]

        split = max(1, min(n - 1, int(round(train_ratio * n))))

        Xtr = [feats[idx[i]] for i in range(split)]
        Xte = [feats[idx[i]] for i in range(split, n)]
        ytr = [labs[idx[i]] for i in range(split)]
        yte = [labs[idx[i]] for i in range(split, n)]

        assert len(Xtr) == split and len(Xte) == n - split
        assert all(len(row) == d for row in Xtr + Xte)

        return Dataset(
            X_train=Xtr,
            y_train=ytr,
            X_test=Xte,
            y_test=yte,
        )


