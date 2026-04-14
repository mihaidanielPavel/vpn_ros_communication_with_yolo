#!/usr/bin/env python3
"""
Summarize experiment JSONL metrics and generate report-ready comparisons.

Supports:
- single JSONL file or recursive directory input
- communication speed analysis (E2E + RTT + node timings)
- model comparison (e.g. 26n/26s/26m and .engine variants)
- board load and power/energy analysis
- capacity estimate for multiple robots based on single-robot measurements
"""
import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def percentile(arr, q):
    if len(arr) == 0:
        return float("nan")
    return float(np.percentile(arr, q))


def mean_ci95(arr):
    """Normal approx. 95% CI for the mean (large-n experiments)."""
    n = len(arr)
    if n < 2:
        return float("nan"), float("nan")
    m = float(arr.mean())
    se = float(arr.std(ddof=1) / np.sqrt(n))
    z = 1.96
    return m - z * se, m + z * se


def metric_stats(arr):
    arr = np.array(arr, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return None
    lo, hi = mean_ci95(arr)
    return {
        "count": int(len(arr)),
        "mean": float(arr.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p90": percentile(arr, 90),
        "p95": percentile(arr, 95),
        "max": float(arr.max()),
    }


def safe_metric_name(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def model_short_name(model_path):
    if not model_path:
        return "unknown_model"
    base = os.path.basename(str(model_path))
    return os.path.splitext(base)[0]


def discover_jsonl_files(path_value):
    p = Path(path_value)
    if not p.exists():
        raise FileNotFoundError(f"Input path does not exist: {p}")
    if p.is_file():
        if p.suffix.lower() != ".jsonl":
            raise ValueError(f"Input file must be .jsonl: {p}")
        return [p]
    return sorted(x for x in p.rglob("*.jsonl") if x.is_file())


def print_stats_table(series, title=None):
    if title:
        print(f"\n== {title} ==")
    print("metric\tcount\tmean\tci95_low\tci95_high\tp90\tp95\tmax")
    for name in sorted(series.keys()):
        stats = metric_stats(series[name])
        if not stats:
            continue
        print(
            f"{name}\t{stats['count']}\t{stats['mean']:.4f}\t{stats['ci95_low']:.4f}\t{stats['ci95_high']:.4f}\t"
            f"{stats['p90']:.4f}\t{stats['p95']:.4f}\t{stats['max']:.4f}"
        )


def estimate_capacity(row, target_util_pct, assume_e2e_budget_ms):
    factors = []
    reasons = []
    for key in ("cpu_mean_pct", "gpu_mean_pct", "ram_mean_pct"):
        util = row.get(key)
        if util is None or util <= 0.0:
            continue
        factor = target_util_pct / util
        factors.append(factor)
        reasons.append((key, util, factor))
    e2e_p95 = row.get("e2e_p95_ms")
    if e2e_p95 and assume_e2e_budget_ms > 0:
        latency_factor = assume_e2e_budget_ms / e2e_p95
        factors.append(latency_factor)
        reasons.append(("e2e_p95_ms", e2e_p95, latency_factor))

    if not factors:
        return None, reasons
    est_total = max(1, int(math.floor(min(factors))))
    return est_total, reasons


def save_plots(global_series, per_file_payloads, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    hist_dir = output_dir / "histograms"
    box_dir = output_dir / "boxplots"
    hist_dir.mkdir(parents=True, exist_ok=True)
    box_dir.mkdir(parents=True, exist_ok=True)

    for metric in sorted(global_series.keys()):
        arr = np.array(global_series[metric], dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            continue

        plt.figure(figsize=(8, 4.8))
        plt.hist(arr, bins=30)
        plt.axvline(arr.mean(), linestyle="--", linewidth=1.5, label=f"mean={arr.mean():.3f}")
        p95 = percentile(arr, 95)
        plt.axvline(p95, linestyle=":", linewidth=1.5, label=f"p95={p95:.3f}")
        plt.title(f"{metric} - histogram")
        plt.xlabel(metric)
        plt.ylabel("count")
        plt.legend()
        plt.tight_layout()
        plt.savefig(hist_dir / f"{safe_metric_name(metric)}_hist.png", dpi=150)
        plt.close()

        labels = []
        values = []
        for exp_name in sorted(per_file_payloads.keys()):
            exp_series = per_file_payloads[exp_name]["series"]
            if metric not in exp_series:
                continue
            series_arr = np.array(exp_series[metric], dtype=np.float64)
            series_arr = series_arr[np.isfinite(series_arr)]
            if len(series_arr) == 0:
                continue
            labels.append(exp_name)
            values.append(series_arr)

        if len(values) >= 2:
            plt.figure(figsize=(max(8, 0.7 * len(values)), 5.2))
            plt.boxplot(values, labels=labels, showfliers=False)
            plt.xticks(rotation=45, ha="right")
            plt.title(f"{metric} - per experiment")
            plt.ylabel(metric)
            plt.tight_layout()
            plt.savefig(box_dir / f"{safe_metric_name(metric)}_by_experiment.png", dpi=150)
            plt.close()


def save_comparison_plots(report_rows, output_dir):
    if not report_rows:
        return
    summary_dir = output_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    labels = [r["experiment"] for r in report_rows]

    def bar_plot(metric_key, title, ylabel, filename):
        vals = [r.get(metric_key, np.nan) for r in report_rows]
        finite = np.array(vals, dtype=np.float64)
        if not np.isfinite(finite).any():
            return
        plt.figure(figsize=(max(8, 0.75 * len(labels)), 4.8))
        plt.bar(labels, vals)
        plt.xticks(rotation=45, ha="right")
        plt.title(title)
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(summary_dir / filename, dpi=150)
        plt.close()

    bar_plot("e2e_p95_ms", "E2E latency p95 by experiment", "ms", "comm_e2e_p95.png")
    bar_plot("rtt_p95_ms", "RTT p95 by experiment", "ms", "comm_rtt_p95.png")
    bar_plot("node_total_mean_ms", "Node total mean time by experiment", "ms", "node_total_mean_ms.png")
    bar_plot("yolo_inf_mean_ms", "YOLO inference mean by model/experiment", "ms", "model_inference_mean_ms.png")
    bar_plot("power_mean_w", "Board power mean by experiment", "W", "power_mean_w.png")
    bar_plot("cpu_mean_pct", "CPU mean by experiment", "%", "cpu_mean_pct.png")
    bar_plot("gpu_mean_pct", "GPU mean by experiment", "%", "gpu_mean_pct.png")
    bar_plot("ram_mean_pct", "RAM mean by experiment", "%", "ram_mean_pct.png")


def write_capacity_report(report_rows, output_dir, target_util_pct, assume_e2e_budget_ms):
    out = output_dir / "capacity_report.txt"
    lines = []
    lines.append("Capacity estimate (single-robot measurements -> multi-robot assumption)")
    lines.append(f"Assumed max sustainable utilization: {target_util_pct:.1f}%")
    lines.append(f"Assumed acceptable p95 E2E latency budget: {assume_e2e_budget_ms:.1f} ms")
    lines.append("")
    for r in report_rows:
        est_total, reasons = estimate_capacity(r, target_util_pct, assume_e2e_budget_ms)
        lines.append(f"Experiment: {r['experiment']}")
        lines.append(
            f"  model={r.get('model_short','unknown')} imgsz={r.get('imgsz')} "
            f"e2e_p95_ms={r.get('e2e_p95_ms')} cpu={r.get('cpu_mean_pct')} "
            f"gpu={r.get('gpu_mean_pct')} ram={r.get('ram_mean_pct')}"
        )
        if est_total is None:
            lines.append("  estimated_concurrent_robots: N/A (insufficient telemetry)")
        else:
            lines.append(f"  estimated_concurrent_robots: {est_total}")
            for key, util, factor in reasons:
                lines.append(f"    limiter_component={key}, observed={util:.3f}, scale_factor={factor:.3f}")
        lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Analyze experiment JSONL metrics")
    ap.add_argument("input_path", help="Path to a JSONL file or a directory containing JSONL files")
    ap.add_argument("--model", default=None, help="Filter yolo rows by model_path substring")
    ap.add_argument("--imgsz", type=int, default=None, help="Filter yolo rows by imgsz")
    ap.add_argument("--output-dir", default="analysis_plots", help="Directory where plots will be saved")
    ap.add_argument(
        "--target-util-pct",
        type=float,
        default=85.0,
        help="Assumed max sustainable utilization for capacity estimate",
    )
    ap.add_argument(
        "--assume-e2e-budget-ms",
        type=float,
        default=250.0,
        help="Assumed acceptable p95 end-to-end latency budget",
    )
    args = ap.parse_args()

    yolo_keys = [
        "decode_ms",
        "yolo_preprocess_ms",
        "yolo_inference_ms",
        "yolo_postprocess_ms",
        "total_node_ms",
        "e2e_latency_ms",
        "num_detections",
        "mean_detection_score",
        "max_detection_score",
    ]
    board_keys = ["cpu_percent", "ram_used_mb", "ram_total_mb", "gpu_percent", "power_w"]
    rtt_keys = ["rtt_ms"]
    link_keys = ["signal_dbm"]

    input_files = discover_jsonl_files(args.input_path)
    if not input_files:
        print("No JSONL files found.", file=sys.stderr)
        return 1

    global_series = defaultdict(list)
    per_file_payloads = {}
    group_meta = None

    for fp in input_files:
        series = defaultdict(list)
        meta = {
            "model_path": None,
            "imgsz": None,
            "conf_threshold": None,
            "t_min": None,
            "t_max": None,
        }
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue

                t_ros = row.get("t_ros")
                if isinstance(t_ros, (float, int)):
                    t_ros = float(t_ros)
                    meta["t_min"] = t_ros if meta["t_min"] is None else min(meta["t_min"], t_ros)
                    meta["t_max"] = t_ros if meta["t_max"] is None else max(meta["t_max"], t_ros)

                kind = row.get("kind")
                if kind == "yolo":
                    if args.model and args.model not in str(row.get("model_path", "")):
                        continue
                    if args.imgsz is not None and row.get("imgsz") != args.imgsz:
                        continue
                    group_meta = (row.get("model_path"), row.get("imgsz"), row.get("conf_threshold"))
                    if meta["model_path"] is None:
                        meta["model_path"] = row.get("model_path")
                    if meta["imgsz"] is None:
                        meta["imgsz"] = row.get("imgsz")
                    if meta["conf_threshold"] is None:
                        meta["conf_threshold"] = row.get("conf_threshold")
                    for k in yolo_keys:
                        if k in row and row[k] is not None:
                            value = float(row[k])
                            series[f"yolo.{k}"].append(value)
                            global_series[f"yolo.{k}"].append(value)
                elif kind == "board":
                    bid = (row.get("board_id") or "").strip()
                    prefix = f"board.{bid}." if bid else "board."
                    for k in board_keys:
                        if k in row and row[k] is not None:
                            value = float(row[k])
                            series[f"{prefix}{k}"].append(value)
                            global_series[f"{prefix}{k}"].append(value)
                elif kind == "rtt":
                    for k in rtt_keys:
                        if k in row and row[k] is not None:
                            value = float(row[k])
                            series[f"rtt.{k}"].append(value)
                            global_series[f"rtt.{k}"].append(value)
                elif kind == "link":
                    for k in link_keys:
                        if k in row and row[k] is not None:
                            value = float(row[k])
                            series[f"link.{k}"].append(value)
                            global_series[f"link.{k}"].append(value)
        per_file_payloads[fp.stem] = {"series": series, "meta": meta}

    print(f"Processed {len(input_files)} JSONL file(s).")
    if group_meta:
        print("Filter / group:", group_meta)
    print_stats_table(global_series, title="Combined stats")

    if len(input_files) > 1:
        for fp in input_files:
            name = fp.stem
            payload = per_file_payloads[name]
            if payload["series"]:
                print_stats_table(payload["series"], title=f"Per-file stats: {name}")

    report_rows = []
    for fp in input_files:
        name = fp.stem
        payload = per_file_payloads[name]
        series = payload["series"]
        meta = payload["meta"]
        duration_s = None
        if meta["t_min"] is not None and meta["t_max"] is not None and meta["t_max"] >= meta["t_min"]:
            duration_s = meta["t_max"] - meta["t_min"]
        row = {
            "experiment": name,
            "model_path": meta["model_path"],
            "model_short": model_short_name(meta["model_path"]),
            "imgsz": meta["imgsz"],
            "duration_s": duration_s,
        }

        s = metric_stats(series.get("yolo.e2e_latency_ms", []))
        row["e2e_p95_ms"] = s["p95"] if s else None
        s = metric_stats(series.get("rtt.rtt_ms", []))
        row["rtt_p95_ms"] = s["p95"] if s else None
        s = metric_stats(series.get("yolo.total_node_ms", []))
        row["node_total_mean_ms"] = s["mean"] if s else None
        s = metric_stats(series.get("yolo.yolo_inference_ms", []))
        row["yolo_inf_mean_ms"] = s["mean"] if s else None

        cpu_arr = series.get("board.orin.cpu_percent", []) or series.get("board.cpu_percent", [])
        gpu_arr = series.get("board.orin.gpu_percent", []) or series.get("board.gpu_percent", [])
        ram_used_arr = series.get("board.orin.ram_used_mb", []) or series.get("board.ram_used_mb", [])
        ram_tot_arr = series.get("board.orin.ram_total_mb", []) or series.get("board.ram_total_mb", [])
        pwr_arr = series.get("board.orin.power_w", []) or series.get("board.power_w", [])

        s = metric_stats(cpu_arr)
        row["cpu_mean_pct"] = s["mean"] if s else None
        s = metric_stats(gpu_arr)
        row["gpu_mean_pct"] = s["mean"] if s else None
        s = metric_stats(pwr_arr)
        row["power_mean_w"] = s["mean"] if s else None

        row["ram_mean_pct"] = None
        if ram_used_arr and ram_tot_arr:
            ru = np.array(ram_used_arr, dtype=np.float64)
            rt = np.array(ram_tot_arr, dtype=np.float64)
            n = min(len(ru), len(rt))
            if n > 0:
                rt = rt[:n]
                ru = ru[:n]
                valid = rt > 0.0
                if np.any(valid):
                    ram_pct = 100.0 * (ru[valid] / rt[valid])
                    row["ram_mean_pct"] = float(np.mean(ram_pct))

        if row["power_mean_w"] is not None and duration_s is not None and duration_s > 0:
            row["energy_wh"] = row["power_mean_w"] * duration_s / 3600.0
        else:
            row["energy_wh"] = None
        report_rows.append(row)

    print("\n== Experiment comparison report ==")
    print(
        "experiment\tmodel\timgsz\te2e_p95_ms\trtt_p95_ms\tyolo_inf_mean_ms\t"
        "cpu_mean_pct\tgpu_mean_pct\tram_mean_pct\tpower_mean_w\tduration_s\tenergy_Wh"
    )
    for r in report_rows:
        print(
            f"{r['experiment']}\t{r['model_short']}\t{r['imgsz']}\t{r['e2e_p95_ms']}\t"
            f"{r['rtt_p95_ms']}\t{r['yolo_inf_mean_ms']}\t{r['cpu_mean_pct']}\t"
            f"{r['gpu_mean_pct']}\t{r['ram_mean_pct']}\t{r['power_mean_w']}\t"
            f"{r['duration_s']}\t{r['energy_wh']}"
        )

    out_dir = Path(args.output_dir)
    save_plots(global_series, per_file_payloads, out_dir)
    save_comparison_plots(report_rows, out_dir)
    write_capacity_report(report_rows, out_dir, args.target_util_pct, args.assume_e2e_budget_ms)
    print(f"\nSaved plots to: {out_dir.resolve()}")
    print(f"Saved capacity report to: {(out_dir / 'capacity_report.txt').resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
#!/usr/bin/env python3
"""
Summarize JSONL from experiment_metrics_logger: mean, p90, p95, max, count.
Optionally filter by model_path and imgsz (must match logged yolo rows).

This script accepts either:
- a single JSONL file, or
- a directory containing JSONL files (recursively).

It can also save histogram and per-experiment boxplot figures for each metric.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def percentile(arr, q):
    if len(arr) == 0:
        return float("nan")
    return float(np.percentile(arr, q))


def mean_ci95(arr):
    """Normal approx. 95% CI for the mean (large-n experiments)."""
    n = len(arr)
    if n < 2:
        return float("nan"), float("nan")
    m = float(arr.mean())
    se = float(arr.std(ddof=1) / np.sqrt(n))
    z = 1.96
    return m - z * se, m + z * se


def safe_metric_name(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def discover_jsonl_files(path_value):
    p = Path(path_value)
    if not p.exists():
        raise FileNotFoundError(f"Input path does not exist: {p}")
    if p.is_file():
        if p.suffix.lower() != ".jsonl":
            raise ValueError(f"Input file must be .jsonl: {p}")
        return [p]
    return sorted(x for x in p.rglob("*.jsonl") if x.is_file())


def print_stats_table(series, title=None):
    if title:
        print(f"\n== {title} ==")
    print("metric\tcount\tmean\tci95_low\tci95_high\tp90\tp95\tmax")
    for name in sorted(series.keys()):
        arr = np.array(series[name], dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            continue
        lo, hi = mean_ci95(arr)
        print(
            f"{name}\t{len(arr)}\t{arr.mean():.4f}\t{lo:.4f}\t{hi:.4f}\t"
            f"{percentile(arr, 90):.4f}\t{percentile(arr, 95):.4f}\t{arr.max():.4f}"
        )


def save_plots(global_series, per_file_series, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    hist_dir = output_dir / "histograms"
    box_dir = output_dir / "boxplots"
    hist_dir.mkdir(parents=True, exist_ok=True)
    box_dir.mkdir(parents=True, exist_ok=True)

    for metric in sorted(global_series.keys()):
        arr = np.array(global_series[metric], dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            continue

        # Histogram across all selected data points for this metric.
        plt.figure(figsize=(8, 4.8))
        plt.hist(arr, bins=30)
        plt.axvline(arr.mean(), linestyle="--", linewidth=1.5, label=f"mean={arr.mean():.3f}")
        p95 = percentile(arr, 95)
        plt.axvline(p95, linestyle=":", linewidth=1.5, label=f"p95={p95:.3f}")
        plt.title(f"{metric} - histogram")
        plt.xlabel(metric)
        plt.ylabel("count")
        plt.legend()
        plt.tight_layout()
        plt.savefig(hist_dir / f"{safe_metric_name(metric)}_hist.png", dpi=150)
        plt.close()

        # Boxplot per experiment/file for this metric.
        labels = []
        values = []
        for file_name in sorted(per_file_series.keys()):
            if metric not in per_file_series[file_name]:
                continue
            series_arr = np.array(per_file_series[file_name][metric], dtype=np.float64)
            series_arr = series_arr[np.isfinite(series_arr)]
            if len(series_arr) == 0:
                continue
            labels.append(file_name)
            values.append(series_arr)

        if len(values) >= 2:
            plt.figure(figsize=(max(8, 0.7 * len(values)), 5.2))
            plt.boxplot(values, tick_labels=labels, showfliers=False)
            plt.xticks(rotation=45, ha="right")
            plt.title(f"{metric} - per experiment")
            plt.ylabel(metric)
            plt.tight_layout()
            plt.savefig(box_dir / f"{safe_metric_name(metric)}_by_experiment.png", dpi=150)
            plt.close()


def main():
    ap = argparse.ArgumentParser(description="Analyze experiment JSONL metrics")
    ap.add_argument(
        "input_path",
        help="Path to a JSONL file or a directory containing JSONL files",
    )
    ap.add_argument("--model", default=None, help="Filter yolo rows by model_path substring")
    ap.add_argument("--imgsz", type=int, default=None, help="Filter yolo rows by imgsz")
    ap.add_argument(
        "--output-dir",
        default="analysis_plots",
        help="Directory where plots will be saved",
    )
    args = ap.parse_args()

    yolo_keys = [
        "decode_ms",
        "yolo_preprocess_ms",
        "yolo_inference_ms",
        "yolo_postprocess_ms",
        "total_node_ms",
        "e2e_latency_ms",
        "num_detections",
        "mean_detection_score",
        "max_detection_score",
    ]
    board_keys = ["cpu_percent", "ram_used_mb", "gpu_percent"]
    rtt_keys = ["rtt_ms"]
    link_keys = ["signal_dbm"]

    input_files = discover_jsonl_files(args.input_path)
    if not input_files:
        print("No JSONL files found.", file=sys.stderr)
        return 1

    global_series = defaultdict(list)
    per_file_series = {}
    group_meta = None

    for fp in input_files:
        series = defaultdict(list)
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                kind = row.get("kind")
                if kind == "yolo":
                    if args.model and args.model not in str(row.get("model_path", "")):
                        continue
                    if args.imgsz is not None and row.get("imgsz") != args.imgsz:
                        continue
                    group_meta = (row.get("model_path"), row.get("imgsz"), row.get("conf_threshold"))
                    for k in yolo_keys:
                        if k in row and row[k] is not None:
                            value = float(row[k])
                            series[f"yolo.{k}"].append(value)
                            global_series[f"yolo.{k}"].append(value)
                elif kind == "board":
                    bid = row.get("board_id")
                    prefix = f"board.{bid}." if bid else "board."
                    for k in board_keys:
                        if k in row and row[k] is not None:
                            value = float(row[k])
                            series[f"{prefix}{k}"].append(value)
                            global_series[f"{prefix}{k}"].append(value)
                elif kind == "rtt":
                    for k in rtt_keys:
                        if k in row:
                            value = float(row[k])
                            series[f"rtt.{k}"].append(value)
                            global_series[f"rtt.{k}"].append(value)
                elif kind == "link":
                    for k in link_keys:
                        if k in row:
                            value = float(row[k])
                            series[f"link.{k}"].append(value)
                            global_series[f"link.{k}"].append(value)
        per_file_series[fp.stem] = series

    print(f"Processed {len(input_files)} JSONL file(s).")
    if group_meta:
        print("Filter / group:", group_meta)
    print_stats_table(global_series, title="Combined stats")

    if len(input_files) > 1:
        for fp in input_files:
            name = fp.stem
            if per_file_series[name]:
                print_stats_table(per_file_series[name], title=f"Per-file stats: {name}")

    save_plots(global_series, per_file_series, Path(args.output_dir))
    print(f"\nSaved plots to: {Path(args.output_dir).resolve()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
