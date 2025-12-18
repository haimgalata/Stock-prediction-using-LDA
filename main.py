import argparse
import locale
from pathlib import Path

from dataset_loader import DatasetLoader
from lda_classifier import LdaClassifier
from metrics import (
    accuracy,
    accuracy_by_ticker,
    accuracy_on_labels,
    class_counts,
    confusion,
    fmt_pct,
    macro_f1,
    per_class_hit_rate,
    print_confusion,
    save_predictions,
    save_predictions_simple,
)


def _parse_mode_from_args() -> str | None:
    parser = argparse.ArgumentParser(description="LDA stock / iris prediction in Python")
    parser.add_argument(
        "--iris",
        action="store_true",
        help="run on the Iris dataset instead of stocks",
    )
    parser.add_argument(
        "--stocks",
        "--stock",
        dest="stocks",
        action="store_true",
        help="run on the stocks dataset (default)",
    )
    args, _ = parser.parse_known_args()
    if args.iris:
        return "iris"
    if args.stocks:
        return "stocks"
    return None


def _prompt_mode_interactive() -> str:
    try:
        while True:
            print("Choose dataset to run: [1] IRIS  |  [2] STOCKS")
            s = input("Type 1 or 2 and press Enter: ").strip().lower()
            if s in {"1", "i", "iris"}:
                return "iris"
            if s in {"2", "s", "stock", "stocks"}:
                return "stocks"
            print("קלט לא תקין. נסה שוב.")
    except Exception:
        print("אין קלט אינטראקטיבי – מצב ברירת מחדל: STOCKS.")
        return "stocks"


def main() -> None:
    # Ensure consistent numeric printing (like Locale.US in Java)
    try:
        locale.setlocale(locale.LC_ALL, "en_US.UTF-8")
    except locale.Error:
        # Fallback – not critical
        pass

    # Paths (relative to project root "C:\\Users\\Hagit Galata\\Desktop\\cursor\\stock-lda-project")
    stocks_folder = Path("data")
    # (optional) Iris path – if you ever add iris.csv later, point to it here
    iris_csv_path = Path("data") / "iris.csv"

    # Stock parameters
    epsilon = 0.5  # % for "almost no change"
    bigmove = 2.0  # % for "big move"
    use_log_volume = True
    add_derived = True

    # Shared parameters
    reg = 1e-4

    mode = _parse_mode_from_args()
    if mode is None:
        mode = _prompt_mode_interactive()

    try:
        # 1) Load data
        loader = DatasetLoader()
        if mode == "iris":
            ds = loader.load_iris(str(iris_csv_path), train_ratio=0.7, seed=42)
            k = 3
            print(f"Loaded IRIS. Train={len(ds.X_train)}  Test={len(ds.X_test)}")
        else:
            ds = loader.load_folder(
                str(stocks_folder),
                epsilon_pct=epsilon,
                big_move_pct=bigmove,
                use_log_volume=use_log_volume,
                add_derived=add_derived,
            )
            k = 5
            print(f"Loaded STOCKS. Train={len(ds.X_train)}  Test={len(ds.X_test)}")

        # 2) Train LDA
        lda = LdaClassifier(reg=reg)
        lda.fit(ds.X_train, ds.y_train, num_classes=k)

        # 3) Predict
        y_hat = lda.predict(ds.X_test)

        # 4) Shared reports
        pred_dist = [0] * k
        if k == 5:
            print("Classes: 0=Strong Down, 1=Down, 2=No Change, 3=Up, 4=Strong Up")
        else:
            print("Classes: 0=setosa, 1=versicolor, 2=virginica")
        for v in y_hat:
            if 0 <= v < k:
                pred_dist[v] += 1
        print(
            "Predicted dist: "
            + ", ".join(f"{i}:{pred_dist[i]}" for i in range(k))
        )

        dist = class_counts(ds.y_test, k)
        print(
            "Class dist (test): "
            + ", ".join(f"{i}:{dist[i]}" for i in range(k))
        )

        majority = max(range(k), key=lambda c: dist[c])
        maj_acc = dist[majority] / len(ds.y_test)
        print(f"Baseline (majority={majority}): {fmt_pct(maj_acc)}")

        acc = accuracy(ds.y_test, y_hat)
        print(f"LDA Accuracy: {fmt_pct(acc)}")

        cm = confusion(ds.y_test, y_hat, k)
        print_confusion(cm)

        macro = macro_f1(ds.y_test, y_hat, k)
        print(f"Macro-F1: {fmt_pct(macro)}")

        per_class = per_class_hit_rate(ds.y_test, y_hat, k)
        print(
            "Per-class hit-rate: {"
            + ", ".join(f"{i}:{fmt_pct(per_class[i])}" for i in range(k))
            + "}"
        )

        # 5) Stock-specific reports
        if mode == "stocks":
            big_acc, n_big = accuracy_on_labels(ds.y_test, y_hat, labels=(0, 4))
            print(
                f"Big-move accuracy (|ret|>= 2.0%), n={int(n_big)}: "
                f"{fmt_pct(big_acc)}"
            )

            by_ticker = accuracy_by_ticker(ds.tickers_test, ds.y_test, y_hat)
            print("By ticker:")
            for t, v in by_ticker.items():
                print(f"  {t}  {fmt_pct(v)}")

        # 6) Save predictions
        out = Path("predictions.csv" if mode == "stocks" else "predictions_iris.csv")
        if mode == "stocks":
            save_predictions(
                out,
                ds.dates_test,
                ds.tickers_test,
                ds.y_test,
                y_hat,
            )
        else:
            save_predictions_simple(out, ds.y_test, y_hat)
        print(f"Saved: {out.resolve()}")

    except Exception as e:
        print(f"ERROR: {e}")
        raise


if __name__ == "__main__":
    main()


