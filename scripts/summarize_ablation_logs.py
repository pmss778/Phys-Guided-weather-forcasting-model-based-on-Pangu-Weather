#!/usr/bin/env python3
import csv
import glob
import os
import re
import statistics

LOG_PATTERN = os.getenv("PANGU_ABLATION_LOG_GLOB", "logs/ablation_*.log")
OUTPUT_CSV = os.getenv("PANGU_ABLATION_SUMMARY_CSV", "logs/ablation_summary.csv")
INCLUDE_UNSEEDED = os.getenv("PANGU_ABLATION_INCLUDE_UNSEEDED", "0").lower() in ("1", "true", "yes", "y", "on")

LOSS_RE = re.compile(r"Mean L1 Training Loss:\s*([0-9]+(?:\.[0-9]+)?)")
TIME_RE = re.compile(r"Elapsed training time:\s*([0-9]+(?:\.[0-9]+)?)")


def parse_log(path):
    text = ""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    loss_match = LOSS_RE.search(text)
    time_match = TIME_RE.search(text)

    variant = "unknown"
    seed = "unknown"

    base = os.path.basename(path)
    if "full" in base:
        variant = "full"
    elif "paa_phys_op" in base:
        variant = "paa_phys_op"
    elif "spec" in base:
        variant = "spec"
    elif "op" in base:
        variant = "op"
    elif "paa_phys_scl" in base:
        variant = "paa_phys_scl"
    elif "paa_scl" in base:
        variant = "paa_scl"
    elif "phys_scl" in base:
        variant = "phys_scl"
    elif "scl" in base:
        variant = "scl"
    elif "paa_phys" in base:
        variant = "paa_phys"
    elif "baseline" in base:
        variant = "baseline"
    elif "phys" in base:
        variant = "phys"
    elif "paa" in base:
        variant = "paa"

    seed_match = re.search(r"seed(\d+)", base)
    if seed_match:
        seed = seed_match.group(1)

    return {
        "log_file": path,
        "variant": variant,
        "seed": seed,
        "mean_l1_train_loss": float(loss_match.group(1)) if loss_match else None,
        "elapsed_train_time_sec": float(time_match.group(1)) if time_match else None,
    }


def main():
    paths = sorted(glob.glob(LOG_PATTERN))
    rows = [parse_log(p) for p in paths]

    has_seeded = any(row["seed"] != "unknown" for row in rows)
    if has_seeded and not INCLUDE_UNSEEDED:
        rows = [row for row in rows if row["seed"] != "unknown"]

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "log_file",
                "variant",
                "seed",
                "mean_l1_train_loss",
                "elapsed_train_time_sec",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    grouped = {}
    for row in rows:
        key = row["variant"]
        grouped.setdefault(key, []).append(row)

    print(f"Wrote {len(rows)} rows to {OUTPUT_CSV}")
    for variant in sorted(grouped.keys()):
        vals = [r["mean_l1_train_loss"] for r in grouped[variant] if r["mean_l1_train_loss"] is not None]
        times = [r["elapsed_train_time_sec"] for r in grouped[variant] if r["elapsed_train_time_sec"] is not None]
        if vals:
            mean_loss = statistics.mean(vals)
            std_loss = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            mean_time = statistics.mean(times) if times else float("nan")
            print(
                f"{variant}: n={len(vals)} mean_loss={mean_loss:.6f} std_loss={std_loss:.6f} mean_time={mean_time:.3f}s"
            )


if __name__ == "__main__":
    main()
