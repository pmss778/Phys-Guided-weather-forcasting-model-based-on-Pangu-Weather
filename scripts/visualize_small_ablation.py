#!/usr/bin/env python3
import csv
import glob
import os
import re
from collections import OrderedDict

LOG_GLOB = os.getenv("PANGU_VARIANT_LOG_GLOB", "logs/variant_*_seed*.log")
OUT_CSV = os.getenv("PANGU_VARIANT_SUMMARY_CSV", "logs/variant_small_ablation_summary.csv")
OUT_PNG = os.getenv("PANGU_VARIANT_SUMMARY_PNG", "logs/variant_small_ablation.png")

RE_TOTAL = re.compile(r"Mean L1 Training Loss:\s*([0-9]+(?:\.[0-9]+)?)")
RE_DATA = re.compile(r"Mean Data Loss:\s*([0-9]+(?:\.[0-9]+)?)")
RE_PHYS = re.compile(r"Mean Physics Loss:\s*([0-9]+(?:\.[0-9]+)?)")
RE_OP = re.compile(r"Mean Operator Loss:\s*([0-9]+(?:\.[0-9]+)?)")
RE_SPEC = re.compile(r"Mean Spectral Loss:\s*([0-9]+(?:\.[0-9]+)?)")
RE_TIME = re.compile(r"Elapsed training time:\s*([0-9]+(?:\.[0-9]+)?)")
RE_RM = re.compile(r"R_m:\s*([0-9]+(?:\.[0-9]+)?)")
RE_RE = re.compile(r"R_e:\s*([0-9]+(?:\.[0-9]+)?)")

RE_MSE_VAR = re.compile(r"\| MSE\s+([A-Z0-9]+):\s*([0-9]+(?:\.[0-9]+)?)")
RE_ACC_VAR = re.compile(r"\| ACC\s+([A-Z0-9]+):\s*([0-9]+(?:\.[0-9]+)?)")
RE_RMSE_24 = re.compile(r"RMSE_24h\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)")
RE_RMSE_72 = re.compile(r"RMSE_72h\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)")


def parse_variant_name(path):
    base = os.path.basename(path)
    # variant_<name>_seedN_yyyymmdd_hhmmss.log
    m = re.match(r"variant_(.+?)_seed\d+_\d{8}_\d{6}\.log", base)
    if m:
        return m.group(1)
    # fallback
    m = re.match(r"variant_(.+?)_seed\d+.*\.log", base)
    return m.group(1) if m else "unknown"


def parse_file(path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    rmse_by_var = {m.group(1): float(m.group(2)) for m in RE_MSE_VAR.finditer(text)}
    acc_by_var = {m.group(1): float(m.group(2)) for m in RE_ACC_VAR.finditer(text)}
    rmse_mean = (sum(rmse_by_var.values()) / len(rmse_by_var)) if rmse_by_var else None
    acc_mean = (sum(acc_by_var.values()) / len(acc_by_var)) if acc_by_var else None

    rmse24 = float(RE_RMSE_24.search(text).group(1)) if RE_RMSE_24.search(text) else None
    rmse72 = float(RE_RMSE_72.search(text).group(1)) if RE_RMSE_72.search(text) else None
    rolling_g = ((rmse72 - rmse24) / 48.0) if (rmse24 is not None and rmse72 is not None) else None

    return {
        "log_file": path,
        "variant": parse_variant_name(path),
        "mean_total_loss": float(RE_TOTAL.search(text).group(1)) if RE_TOTAL.search(text) else None,
        "mean_data_loss": float(RE_DATA.search(text).group(1)) if RE_DATA.search(text) else None,
        "mean_phys_loss": float(RE_PHYS.search(text).group(1)) if RE_PHYS.search(text) else 0.0,
        "mean_op_loss": float(RE_OP.search(text).group(1)) if RE_OP.search(text) else 0.0,
        "mean_spec_loss": float(RE_SPEC.search(text).group(1)) if RE_SPEC.search(text) else 0.0,
        "R_m": float(RE_RM.search(text).group(1)) if RE_RM.search(text) else None,
        "R_e": float(RE_RE.search(text).group(1)) if RE_RE.search(text) else None,
        "RMSE_mean": rmse_mean,
        "ACC_mean": acc_mean,
        "G": rolling_g,
        "elapsed_train_time_sec": float(RE_TIME.search(text).group(1)) if RE_TIME.search(text) else None,
    }


def keep_latest_per_variant(rows):
    latest = OrderedDict()
    for row in sorted(rows, key=lambda r: r["log_file"]):
        latest[row["variant"]] = row
    return list(latest.values())


def write_csv(rows, out_csv):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "variant",
                "mean_total_loss",
                "mean_data_loss",
                "mean_phys_loss",
                "mean_op_loss",
                "mean_spec_loss",
                "R_m",
                "R_e",
                "RMSE_mean",
                "ACC_mean",
                "G",
                "elapsed_train_time_sec",
                "log_file",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def draw_plot(rows, out_png):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"matplotlib unavailable, skip plotting: {e}")
        return False

    variants = [r["variant"] for r in rows]
    total = [r["mean_total_loss"] or 0.0 for r in rows]
    data = [r["mean_data_loss"] or 0.0 for r in rows]
    phys = [r["mean_phys_loss"] or 0.0 for r in rows]
    op = [r["mean_op_loss"] or 0.0 for r in rows]
    spec = [r["mean_spec_loss"] or 0.0 for r in rows]

    x = list(range(len(variants)))

    rm = [r.get("R_m") or 0.0 for r in rows]
    re = [r.get("R_e") or 0.0 for r in rows]
    rmse_m = [r.get("RMSE_mean") or 0.0 for r in rows]
    acc_m = [r.get("ACC_mean") or 0.0 for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=150)

    axes[0, 0].bar(x, total, color="#4C78A8", alpha=0.9, label="Total")
    axes[0, 0].bar(x, data, color="#72B7B2", alpha=0.9, label="Data")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(variants, rotation=30, ha="right")
    axes[0, 0].set_title("Mean Training Loss by Variant")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()

    axes[0, 1].bar(x, phys, label="Physics", color="#F58518")
    axes[0, 1].bar(x, op, bottom=phys, label="Operator", color="#E45756")
    bottoms = [phys[i] + op[i] for i in range(len(phys))]
    axes[0, 1].bar(x, spec, bottom=bottoms, label="Spectral", color="#54A24B")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(variants, rotation=30, ha="right")
    axes[0, 1].set_title("Auxiliary Branch Loss (Unweighted)")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend()

    axes[1, 0].bar(x, rm, color="#E45756", alpha=0.9, label="R_m")
    axes[1, 0].bar(x, re, color="#54A24B", alpha=0.6, label="R_e")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(variants, rotation=30, ha="right")
    axes[1, 0].set_title("Conservation Consistency Metrics")
    axes[1, 0].set_ylabel("Residual")
    axes[1, 0].legend()

    axes[1, 1].bar(x, rmse_m, color="#4C78A8", alpha=0.9, label="RMSE")
    axes[1, 1].bar(x, acc_m, color="#72B7B2", alpha=0.8, label="ACC")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(variants, rotation=30, ha="right")
    axes[1, 1].set_title("Forecast Skill Metrics (if logged)")
    axes[1, 1].set_ylabel("Metric")
    axes[1, 1].legend()

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return True


def main():
    paths = sorted(glob.glob(LOG_GLOB))
    if not paths:
        raise SystemExit(f"No logs matched: {LOG_GLOB}")

    rows = [parse_file(p) for p in paths]
    rows = keep_latest_per_variant(rows)

    preferred_order = ["baseline", "paa", "phys", "op", "spec", "paa_phys", "paa_phys_op", "full"]
    rank = {name: i for i, name in enumerate(preferred_order)}
    rows.sort(key=lambda r: rank.get(r["variant"], 999))

    write_csv(rows, OUT_CSV)
    plotted = draw_plot(rows, OUT_PNG)

    print(f"Wrote summary CSV: {OUT_CSV}")
    if plotted:
        print(f"Wrote plot PNG: {OUT_PNG}")
    else:
        print("Plot not generated (matplotlib unavailable)")

    def fmt(v):
        if v is None:
            return "None"
        if isinstance(v, (float, int)):
            return f"{v:.4f}"
        return str(v)

    for r in rows:
        print(
            f"{r['variant']}: total={fmt(r['mean_total_loss'])} data={fmt(r['mean_data_loss'])} "
            f"phys={fmt(r['mean_phys_loss'])} op={fmt(r['mean_op_loss'])} spec={fmt(r['mean_spec_loss'])} "
            f"R_m={fmt(r['R_m'])} R_e={fmt(r['R_e'])} RMSE={fmt(r['RMSE_mean'])} ACC={fmt(r['ACC_mean'])} G={fmt(r['G'])} "
            f"time={fmt(r['elapsed_train_time_sec'])}"
        )


if __name__ == "__main__":
    main()
