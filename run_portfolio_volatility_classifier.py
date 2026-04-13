#!/usr/bin/env python3
# =========================================================
# Model  102: Portfolio Volatility Classifier
# Domain : Finance & Crypto
# File   : portfolio_volatility_classifier.onnx
# Output : volatility_score
# =========================================================
# Classifies whether a portfolio's current risk profile is low or high volatility.
#
# Input features (shape [1, 5]):
#   [0] beta_norm                      — Portfolio beta / 2
#   [1] concentration                  — Top 3 holdings as fraction of portfolio
#   [2] sector_corr                    — Inter-sector correlation 0–1
#   [3] vix_norm                       — CBOE VIX / 50
#   [4] leverage_ratio                 — Portfolio leverage / 3
#
# Score < 0.5 → LOW VOLATILITY ✅
# Score ≥ 0.5 → HIGH VOLATILITY ⚠️
#
# Run : py run_portfolio_volatility_classifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "portfolio_volatility_classifier.onnx")

print(f"\nLoading portfolio_volatility_classifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "HIGH VOLATILITY ⚠️" if score >= 0.5 else "LOW VOLATILITY ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Portfolio Volatility Classifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Diversified low-beta", "values": [0.4, 0.2, 0.2, 0.2, 0.0], "expected": "LOW VOLATILITY"},
    {"label": "Leveraged concentrated", "values": [1.0, 0.9, 0.8, 0.8, 0.9], "expected": "HIGH VOLATILITY"},
    {"label": "Mixed portfolio", "values": [0.6, 0.5, 0.5, 0.5, 0.3], "expected": "HIGH VOLATILITY"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: beta_norm, concentration, sector_corr, vix_norm, leverage_ratio\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
