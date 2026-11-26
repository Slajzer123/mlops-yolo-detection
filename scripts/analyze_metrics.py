"""ЛР3: аналіз метрик навчання YOLO на основі results.csv.

    python scripts/analyze_metrics.py \
        --results runs/detect/lab03_script/yolo11n_construction_ppe_small/results.csv \
        --output-dir artifacts/lab03/metrics
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def parse_args():
    parser = ArgumentParser(description="Analyze YOLO training metrics from results.csv")
    parser.add_argument("--results", type=str, required=True, help="Path to YOLO results.csv file")
    parser.add_argument("--output-dir", type=str, default="artifacts/lab03/metrics",
                        help="Directory for saving metric summaries and plots")
    return parser.parse_args()


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    return df


def find_column(df: pd.DataFrame, required_parts: list[str]) -> str:
    for column in df.columns:
        if all(part.lower() in column.lower() for part in required_parts):
            return column
    raise KeyError(f"Column with parts {required_parts} was not found. Available: {list(df.columns)}")


def build_metric_summary(df: pd.DataFrame) -> dict:
    epoch_col = "epoch" if "epoch" in df.columns else df.columns[0]
    precision_col = find_column(df, ["precision"])
    recall_col = find_column(df, ["recall"])
    map50_95_col = find_column(df, ["map50-95"])
    map50_col = find_column(df, ["map50("])

    best_row = df.loc[df[map50_95_col].idxmax()]
    last_row = df.loc[df.index[-1]]

    def pick(row):
        return {
            "precision": round(float(row[precision_col]), 5),
            "recall": round(float(row[recall_col]), 5),
            "mAP50": round(float(row[map50_col]), 5),
            "mAP50_95": round(float(row[map50_95_col]), 5),
        }

    return {
        "best_epoch_by_map50_95": int(best_row[epoch_col]),
        "last_epoch": int(last_row[epoch_col]),
        "best_metrics": pick(best_row),
        "last_epoch_metrics": pick(last_row),
        "columns": {"epoch": epoch_col, "precision": precision_col, "recall": recall_col,
                    "mAP50": map50_col, "mAP50_95": map50_95_col},
    }


def save_summary(summary: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "metrics_summary.json"
    json_path.write_text(json.dumps(summary, indent=4, ensure_ascii=False), encoding="utf-8")
    rows = [
        {"stage": "best_epoch_by_mAP50_95", "epoch": summary["best_epoch_by_map50_95"], **summary["best_metrics"]},
        {"stage": "last_epoch", "epoch": summary["last_epoch"], **summary["last_epoch_metrics"]},
    ]
    csv_path = output_dir / "metrics_summary.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"Saved metric summary to: {json_path}")
    print(f"Saved metric table to: {csv_path}")


def plot_main_metrics(df: pd.DataFrame, summary: dict, output_dir: Path) -> None:
    c = summary["columns"]
    best_epoch = summary["best_epoch_by_map50_95"]

    plt.figure(figsize=(7, 4.5))
    plt.plot(df[c["epoch"]], df[c["precision"]], label="precision")
    plt.plot(df[c["epoch"]], df[c["recall"]], label="recall")
    plt.xlabel("Epoch"); plt.ylabel("Metric value")
    plt.title("Precision and Recall during training")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(output_dir / "precision_recall_plot.png", dpi=150); plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.plot(df[c["epoch"]], df[c["mAP50"]], label="mAP50")
    plt.plot(df[c["epoch"]], df[c["mAP50_95"]], label="mAP50-95")
    plt.axvline(best_epoch, color="gray", linestyle="--", label=f"best epoch = {best_epoch}")
    plt.xlabel("Epoch"); plt.ylabel("Metric value")
    plt.title("mAP metrics during training")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(output_dir / "map_plot.png", dpi=150); plt.close()

    loss_cols = [col for col in df.columns if "loss" in col]
    if loss_cols:
        plt.figure(figsize=(7, 4.5))
        for col in loss_cols:
            plt.plot(df[c["epoch"]], df[col], label=col)
        plt.xlabel("Epoch"); plt.ylabel("Loss")
        plt.title("Training and validation losses")
        plt.legend(fontsize=8); plt.grid(True, alpha=0.3); plt.tight_layout()
        plt.savefig(output_dir / "loss_plot.png", dpi=150); plt.close()
    print(f"Saved metric plots to: {output_dir}")


def main():
    args = parse_args()
    results_path = Path(args.results)
    if not results_path.exists():
        raise FileNotFoundError(f"results.csv not found: {results_path}")
    df = normalize_columns(pd.read_csv(results_path))
    summary = build_metric_summary(df)
    output_dir = Path(args.output_dir)
    save_summary(summary, output_dir)
    plot_main_metrics(df, summary, output_dir)
    print("\nMetric analysis completed")
    print(json.dumps({k: v for k, v in summary.items() if k != "columns"}, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
