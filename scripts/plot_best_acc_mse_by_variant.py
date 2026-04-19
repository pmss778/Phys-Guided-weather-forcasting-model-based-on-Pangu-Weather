#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量扫描 ablation 日志，自动选取每个变体 Z500 ACC 最高的 epoch，
生成：
1. Z500、MSL、T850 的 ACC 各变体对比图
2. U850、V850、Z500、MSL 的 MSE 各变体对比图
输出：logs/best_acc_compare.png, logs/best_mse_compare.png
"""
import os
import re
import glob
import matplotlib.pyplot as plt

# 日志路径模式，可根据需要调整
LOG_GLOB = os.getenv("PANGU_ABLATION_LOG_GLOB", "logs/ablation_one_year_fast_serial_1y_seed42_lr5e6_ep5_20260415_102007/ablation1y_*.log")
OUT_ACC = "logs/best_acc_compare.png"
OUT_MSE = "logs/best_mse_compare.png"

# 需要提取的变量
ACC_VARS = ["Z500", "MSL", "T850"]
MSE_VARS = ["U850", "V850", "Z500", "MSL"]

# 正则
RE_ACC = re.compile(r"\\| ACC ([A-Z0-9]+):\\s*([0-9.eE+-]+)")
RE_MSE = re.compile(r"\\| MSE ([A-Z0-9]+):\\s*([0-9.eE+-]+)")
RE_VARIANT = re.compile(r"ablation1y_([a-zA-Z0-9_]+)_seed\\d+\\.log")

def parse_log(log_path):
    """返回该日志中所有 epoch 的 acc/mse 字典列表"""
    acc_list = []
    mse_list = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            accs = dict(RE_ACC.findall(line))
            mses = dict(RE_MSE.findall(line))
            # 转为 float
            if accs:
                accs = {k: float(v) for k, v in accs.items()}
                acc_list.append(accs)
            if mses:
                mses = {k: float(v) for k, v in mses.items()}
                mse_list.append(mses)
    return acc_list, mse_list

def get_variant_name(log_path):
    m = RE_VARIANT.search(os.path.basename(log_path))
    return m.group(1) if m else os.path.basename(log_path)

def main():
    log_paths = sorted(glob.glob(LOG_GLOB))
    variant_best = {}
    for log_path in log_paths:
        acc_list, mse_list = parse_log(log_path)
        if not acc_list:
            continue
        # 找到Z500 ACC最高的epoch
        best_idx = max(range(len(acc_list)), key=lambda i: acc_list[i].get("Z500", float('-inf')))
        best_acc = acc_list[best_idx]
        best_mse = mse_list[best_idx] if best_idx < len(mse_list) else {}
        variant = get_variant_name(log_path)
        variant_best[variant] = {"acc": best_acc, "mse": best_mse}

    # 按变体名排序
    variants = sorted(variant_best.keys())

    # 图1：Z500、MSL、T850 的 ACC
    plt.figure(figsize=(8,5))
    bar_w = 0.2
    x = range(len(variants))
    for i, var in enumerate(ACC_VARS):
        vals = [variant_best[v]["acc"].get(var, 0) for v in variants]
        plt.bar([xx + i*bar_w for xx in x], vals, width=bar_w, label=var)
    plt.xticks([xx + bar_w for xx in x], variants, rotation=30)
    plt.ylabel("ACC")
    plt.title("Best ACC by Variant (Z500 max epoch)")
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(OUT_ACC), exist_ok=True)
    plt.savefig(OUT_ACC)
    plt.close()

    # 图2：U850、V850、Z500、MSL 的 MSE
    plt.figure(figsize=(8,5))
    for i, var in enumerate(MSE_VARS):
        vals = [variant_best[v]["mse"].get(var, 0) for v in variants]
        plt.bar([xx + i*bar_w for xx in x], vals, width=bar_w, label=var)
    plt.xticks([xx + bar_w for xx in x], variants, rotation=30)
    plt.ylabel("MSE")
    plt.title("Best MSE by Variant (Z500 max epoch)")
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(OUT_MSE), exist_ok=True)
    plt.savefig(OUT_MSE)
    plt.close()

    print(f"ACC图已保存: {OUT_ACC}\nMSE图已保存: {OUT_MSE}")

if __name__ == "__main__":
    main()
