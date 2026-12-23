"""explain.py - Explainable-AI helpers for AgriSenceAI.

* CropExplainer      : SHAP (TreeExplainer) explanations for the Random Forest.
                       If SHAP cannot be imported, a clearly-labelled occlusion
                       analysis is used instead (it is NOT SHAP and says so).
* classify()         : compares an input value with a crop's dataset range.
* compare_crops()    : side-by-side comparison of the top crops.
* range_rows()       : geometry for the range bars on the insights page.
"""
import logging

import numpy as np
import pandas as pd

log = logging.getLogger("agrisense.explain")

try:
    import shap
except Exception as exc:  # ImportError, or numba/llvmlite problems on some machines
    shap = None
    log.warning("SHAP could not be imported (%s). Occlusion fallback will be used.", exc)

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# hard_min / hard_max = values the form accepts (physically reasonable limits).
FEATURE_META = {
    "N": {"label": "Nitrogen (N)", "short": "Nitrogen", "unit": "kg/ha", "group": "soil",
          "hard_min": 0, "hard_max": 300, "step": "1",
          "hint": "Nitrogen content from your soil test."},
    "P": {"label": "Phosphorus (P)", "short": "Phosphorus", "unit": "kg/ha", "group": "soil",
          "hard_min": 0, "hard_max": 300, "step": "1",
          "hint": "Phosphorus content from your soil test."},
    "K": {"label": "Potassium (K)", "short": "Potassium", "unit": "kg/ha", "group": "soil",
          "hard_min": 0, "hard_max": 400, "step": "1",
          "hint": "Potassium content from your soil test."},
    "ph": {"label": "Soil pH", "short": "Soil pH", "unit": "", "group": "soil",
           "hard_min": 3, "hard_max": 11, "step": "0.1",
           "hint": "Below 7 is acidic, 7 is neutral, above 7 is alkaline."},
    "temperature": {"label": "Temperature", "short": "Temperature", "unit": "°C", "group": "climate",
                    "hard_min": 0, "hard_max": 50, "step": "0.1",
                    "hint": "Average temperature during the growing season."},
    "humidity": {"label": "Relative Humidity", "short": "Humidity", "unit": "%", "group": "climate",
                 "hard_min": 0, "hard_max": 100, "step": "0.1",
                 "hint": "Average relative humidity of the air."},
    "rainfall": {"label": "Rainfall", "short": "Rainfall", "unit": "mm", "group": "climate",
                 "hard_min": 0, "hard_max": 1000, "step": "0.1",
                 "hint": "Rainfall during the growing season."},
}

CROP_DISPLAY = {
    "kidneybeans": "Kidney beans", "mothbeans": "Moth beans", "mungbean": "Mung bean",
    "blackgram": "Black gram", "pigeonpeas": "Pigeon peas",
}


def crop_display(crop):
    crop = str(crop or "").strip().lower()
    return CROP_DISPLAY.get(crop, crop.capitalize())


def fmt(value):
    try:
        return f"{round(float(value), 2):g}"
    except (TypeError, ValueError):
        return str(value)


def agreement_band(pct):
    """Plain-language band for the Random Forest vote share (NOT a calibrated probability)."""
    if pct >= 80:
        return "High"
    if pct >= 50:
        return "Moderate"
    return "Low"


def classify(value, stat):
    """Return (status, direction) of a value relative to a crop's dataset statistics."""
    if not stat:
        return "Unknown", "ok"
    if stat["q25"] <= value <= stat["q75"]:
        return "Suitable", "ok"
    direction = "low" if value < stat["q25"] else "high"
    if stat["min"] <= value <= stat["max"]:
        return "Moderate", direction
    return "Needs Attention", direction


BADGE = {"Suitable": "suitable", "Moderate": "moderate", "Needs Attention": "attention", "Unknown": "unknown"}
ICON = {"Suitable": "✓", "Moderate": "!", "Needs Attention": "✕", "Unknown": "?"}


def compare_crops(crop_stats, inputs, crops):
    """Compare the user's values with the typical (middle 50%) range of each crop."""
    out = []
    for crop in crops:
        stats = crop_stats.get(str(crop).lower(), {})
        cells, ideal, within = [], 0, 0
        for key in FEATURES:
            meta = FEATURE_META[key]
            st = stats.get(key)
            status, _ = classify(inputs[key], st)
            ideal += status == "Suitable"
            within += status in ("Suitable", "Moderate")
            unit = f" {meta['unit']}" if meta["unit"] else ""
            cells.append({
                "key": key, "label": meta["short"], "value": fmt(inputs[key]), "unit": meta["unit"],
                "status": status, "badge": BADGE[status], "icon": ICON[status],
                "range_text": f"{fmt(st['q25'])}–{fmt(st['q75'])}{unit}" if st else "n/a",
            })
        out.append({"crop": crop, "display": crop_display(crop), "ideal": ideal, "within": within,
                    "total": len(FEATURES), "fit_pct": round(100 * ideal / len(FEATURES)), "cells": cells})
    return out


def range_rows(crop_stats, inputs, crop):
    """Geometry (in %) for drawing 'your value vs. typical range' bars."""
    stats = crop_stats.get(str(crop).lower(), {})
    rows = []
    for key in FEATURES:
        st = stats.get(key)
        if not st:
            continue
        meta = FEATURE_META[key]
        val = float(inputs[key])
        lo, hi = min(st["min"], val), max(st["max"], val)
        pad = ((hi - lo) or 1.0) * 0.05
        lo, hi = lo - pad, hi + pad
        span = hi - lo

        def pct(x):
            return round((x - lo) / span * 100, 1)

        status, _ = classify(val, st)
        rows.append({
            "key": key, "label": meta["label"], "unit": meta["unit"], "value": fmt(val),
            "min": fmt(st["min"]), "max": fmt(st["max"]), "q25": fmt(st["q25"]), "q75": fmt(st["q75"]),
            "min_pct": pct(st["min"]), "max_pct": pct(st["max"]),
            "q25_pct": pct(st["q25"]), "q75_pct": pct(st["q75"]),
            "val_pct": pct(val), "status": status, "badge": BADGE[status],
        })
    return rows


def range_warnings(dataset_ranges, inputs):
    """Soft warnings when a value is outside everything the model was trained on."""
    warnings = []
    for key in FEATURES:
        rng = dataset_ranges.get(key)
        if not rng:
            continue
        meta = FEATURE_META[key]
        if inputs[key] < rng[0] or inputs[key] > rng[1]:
            unit = f" {meta['unit']}" if meta["unit"] else ""
            warnings.append(
                f"{meta['short']} ({fmt(inputs[key])}{unit}) is outside the range the model was trained on "
                f"({fmt(rng[0])}–{fmt(rng[1])}{unit}). Treat this recommendation with extra caution.")
    return warnings


def _strength(value):
    a = abs(value)
    if a >= 0.08:
        return "strong"
    if a >= 0.03:
        return "moderate"
    if a >= 0.005:
        return "slight"
    return "negligible"


def _sentence(key, value, crop, stat, direction, strength):
    meta = FEATURE_META[key]
    name = crop_display(crop)
    unit = f" {meta['unit']}" if meta["unit"] else ""
    if stat:
        if stat["q25"] <= value <= stat["q75"]:
            fit = f"is in the usual range for {name} ({fmt(stat['q25'])}–{fmt(stat['q75'])}{unit})"
        elif stat["min"] <= value <= stat["max"]:
            fit = (f"is inside the wider range seen for {name} ({fmt(stat['min'])}–{fmt(stat['max'])}{unit}) "
                   f"but not the most common one")
        else:
            fit = f"is outside the range seen for {name} in the dataset ({fmt(stat['min'])}–{fmt(stat['max'])}{unit})"
    else:
        fit = "could not be compared with dataset ranges"
    if direction == "positive":
        effect = {"strong": "strongly supports", "moderate": "supports", "slight": "slightly supports"}[strength] \
            + " this recommendation"
    elif direction == "negative":
        effect = {"strong": "strongly lowers", "moderate": "lowers", "slight": "slightly lowers"}[strength] \
            + f" the model's score for {name}"
    else:
        effect = "has almost no effect on the result"
    return f"{meta['short']} ({fmt(value)}{unit}) {fit}, and it {effect}."


class CropExplainer:
    """Explains why the Random Forest scored a crop the way it did."""

    def __init__(self, model, background=None):
        self.model = model
        self.classes = list(model.classes_)
        self.background = background
        self._tree = None
        self.method = "occlusion"
        if shap is not None and hasattr(model, "estimators_"):
            try:
                self._tree = shap.TreeExplainer(model)
                self.method = "shap"
            except Exception:
                log.exception("SHAP TreeExplainer could not be created; using occlusion fallback.")
        log.info("Explainer ready (method=%s)", self.method)

    @staticmethod
    def _frame(inputs):
        return pd.DataFrame([{f: float(inputs[f]) for f in FEATURES}], columns=FEATURES)

    def _shap_values(self, X, idx):
        sv = self._tree.shap_values(X)
        if isinstance(sv, list):          # older SHAP: list of (n, features) per class
            vals = np.asarray(sv[idx])[0]
        else:                             # newer SHAP: (n, features, classes)
            sv = np.asarray(sv)
            vals = sv[0, :, idx] if sv.ndim == 3 else sv[0]
        ev = np.atleast_1d(self._tree.expected_value)
        base = float(ev[idx]) if len(ev) > idx else float(ev[0])
        return np.asarray(vals, dtype=float), base

    def _occlusion_values(self, X, idx):
        bg = self.background
        if bg is None or len(bg) == 0:
            raise RuntimeError("No background data available for occlusion analysis.")
        full = float(self.model.predict_proba(X)[0][idx])
        vals = []
        for f in FEATURES:
            Xm = pd.DataFrame([X.iloc[0].to_dict()] * len(bg), columns=FEATURES)
            Xm[f] = bg[f].to_numpy()
            vals.append(full - float(self.model.predict_proba(Xm)[:, idx].mean()))
        return np.asarray(vals, dtype=float), None

    def explain(self, inputs, crop, crop_stats):
        crop = str(crop).lower()
        X = self._frame(inputs)
        idx = self.classes.index(crop)
        score = float(self.model.predict_proba(X)[0][idx])

        method, base = self.method, None
        vals = None
        if self._tree is not None:
            try:
                vals, base = self._shap_values(X, idx)
                if abs(base + vals.sum() - score) > 1e-2:
                    log.warning("SHAP additivity gap %.4f for crop %s", base + vals.sum() - score, crop)
            except Exception:
                log.exception("SHAP calculation failed; using occlusion fallback.")
                vals = None
        if vals is None:
            method = "occlusion"
            vals, base = self._occlusion_values(X, idx)

        stats = crop_stats.get(crop, {})
        max_abs = float(np.max(np.abs(vals))) or 1.0
        contributions = []
        for key, v in zip(FEATURES, vals):
            strength = _strength(v)
            direction = "neutral" if strength == "negligible" else ("positive" if v > 0 else "negative")
            meta = FEATURE_META[key]
            unit = f" {meta['unit']}" if meta["unit"] else ""
            contributions.append({
                "key": key, "label": meta["short"], "value": float(inputs[key]),
                "value_text": f"{fmt(inputs[key])}{unit}",
                "shap": round(float(v), 4), "signed": f"{v * 100:+.1f} pts",
                "bar_pct": round(abs(float(v)) / max_abs * 50, 1),
                "direction": direction, "strength": strength,
                "text": _sentence(key, float(inputs[key]), crop, stats.get(key), direction, strength),
            })
        contributions.sort(key=lambda c: abs(c["shap"]), reverse=True)

        name = crop_display(crop)
        pos = [c["label"] for c in contributions if c["direction"] == "positive"][:3]
        neg = [c["label"] for c in contributions if c["direction"] == "negative"][:3]
        headline = f"For {name}, the inputs that supported the recommendation most were {', '.join(pos)}." if pos \
            else f"No single input strongly supported {name}; the result comes from many small effects."
        if neg:
            headline += f" Inputs that worked against it: {', '.join(neg)}."
        return {
            "method": method,
            "method_name": "SHAP (TreeExplainer on the Random Forest)" if method == "shap"
            else "Occlusion analysis (SHAP unavailable - this is not SHAP)",
            "crop": crop, "crop_name": name,
            "base_pct": None if base is None else round(base * 100, 1),
            "score_pct": round(score * 100, 1),
            "contributions": contributions, "headline": headline,
        }
