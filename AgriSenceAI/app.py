# app.py - AgriSenceAI: Explainable AI-Powered Agricultural Decision Support System
import json
import logging
import math
import os
import pickle
import re
import secrets
import uuid
import warnings
from logging.handlers import RotatingFileHandler

import numpy as np
import pandas as pd
from flask import (Flask, abort, jsonify, redirect, render_template, request,
                   session, url_for)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # python-dotenv is optional; real environment variables still work
    pass

import assistant
import database
from explain import (BADGE, FEATURE_META, FEATURES, CropExplainer, agreement_band,
                     classify, compare_crops, crop_display, fmt, range_rows, range_warnings)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- logging
def setup_logging():
    root = logging.getLogger()
    if root.handlers:
        return
    root.setLevel(logging.INFO)
    fmt_ = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(fmt_)
    root.addHandler(console)
    try:
        log_dir = os.path.join(BASE_DIR, "logs")
        os.makedirs(log_dir, exist_ok=True)
        fh = RotatingFileHandler(os.path.join(log_dir, "agrisense.log"), maxBytes=500_000, backupCount=2, encoding="utf-8")
        fh.setFormatter(fmt_)
        root.addHandler(fh)
    except OSError:
        pass


setup_logging()
log = logging.getLogger("agrisense.app")

# --------------------------------------------------------------------------- app + security
app = Flask(__name__)
_secret = os.environ.get("FLASK_SECRET_KEY")
if not _secret:
    _secret = secrets.token_hex(32)
    log.warning("FLASK_SECRET_KEY is not set; using a temporary random key (sessions reset on restart). "
                "Set it in your .env file.")
app.secret_key = _secret
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax", MAX_CONTENT_LENGTH=64 * 1024)

database.init_db()


# --------------------------------------------------------------------------- model + dataset
def load_model():
    """Load model.pkl. If it is missing or was saved by an incompatible scikit-learn version,
    retrain it from the dataset with train_models.py (same script, same settings)."""
    from sklearn.exceptions import InconsistentVersionWarning
    model_path = os.path.join(BASE_DIR, "model.pkl")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            with open(model_path, "rb") as fh:
                return pickle.load(fh)
    except Exception as exc:
        log.warning("model.pkl could not be loaded (%s). Retraining from the dataset...", exc)
        import train_models
        train_models.main()
        with open(model_path, "rb") as fh:
            return pickle.load(fh)


model = load_model()

data_path = os.path.join(BASE_DIR, "dataset", "Crop_recommendation.csv")
crop_stats = {}
dataset_ranges = {}
background = None
if os.path.exists(data_path):
    df = pd.read_csv(data_path)
    for crop_name, grp in df.groupby("label"):
        crop_stats[crop_name] = {}
        for f in FEATURES:
            crop_stats[crop_name][f] = {
                "min": round(float(grp[f].min()), 2), "max": round(float(grp[f].max()), 2),
                "q25": round(float(grp[f].quantile(0.25)), 2), "q75": round(float(grp[f].quantile(0.75)), 2),
                "mean": round(float(grp[f].mean()), 2),
            }
    dataset_ranges = {f: (float(df[f].min()), float(df[f].max())) for f in FEATURES}
    background = df[FEATURES].sample(n=min(100, len(df)), random_state=0)
else:
    log.error("Dataset not found at %s - soil/climate analysis will be limited.", data_path)

comparison_data = {}
comparison_json_path = os.path.join(BASE_DIR, "static", "model_comparison.json")
if os.path.exists(comparison_json_path):
    with open(comparison_json_path, "r", encoding="utf-8") as fh:
        comparison_data = json.load(fh)

explainer = CropExplainer(model, background=background)

# Typical-field presets for the "Try a sample" buttons (dataset means per crop).
PRESETS = {}
for _crop in ("rice", "maize", "chickpea", "cotton"):
    if _crop in crop_stats:
        PRESETS[_crop] = {k: crop_stats[_crop][k]["mean"] for k in FEATURES}


# --------------------------------------------------------------------------- CSRF + templating helpers
def csrf_token():
    if "_csrf" not in session:
        session["_csrf"] = secrets.token_hex(16)
    return session["_csrf"]


app.jinja_env.globals["csrf_token"] = csrf_token
app.jinja_env.filters["crop_name"] = crop_display
app.jinja_env.filters["num"] = fmt


@app.before_request
def csrf_protect():
    if request.method == "POST":
        sent = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token") or ""
        token = session.get("_csrf", "")
        if not token or not secrets.compare_digest(str(token), str(sent)):
            log.warning("Rejected POST to %s: bad CSRF token", request.path)
            abort(400, description="Your form session expired. Please go back, refresh the page and try again.")


def get_chat_id():
    if "chat_id" not in session:
        session["chat_id"] = uuid.uuid4().hex
    return session["chat_id"]


# --------------------------------------------------------------------------- validation
_NUMBER_RE = re.compile(r"^-?(\d+(\.\d*)?|\.\d+)$")


def validate_form(form):
    """Validate all seven inputs. Returns (values, errors)."""
    values, errors = {}, {}
    for key in FEATURES:
        meta = FEATURE_META[key]
        unit = f" {meta['unit']}" if meta["unit"] else ""
        raw = (form.get(key) or "").strip().replace(",", ".")
        if raw == "":
            errors[key] = f"Please enter {meta['short']}."
            continue
        if not _NUMBER_RE.match(raw):
            errors[key] = f"{meta['short']} must be a plain number (for example 42 or 6.5)."
            continue
        value = float(raw)
        if not math.isfinite(value) or value < meta["hard_min"] or value > meta["hard_max"]:
            errors[key] = f"{meta['short']} should be between {meta['hard_min']} and {meta['hard_max']}{unit}."
            continue
        values[key] = value
    return values, errors


def form_context(form=None, errors=None, banner=None):
    fields = []
    for key in FEATURES:
        meta = dict(FEATURE_META[key])
        meta["key"] = key
        rng = dataset_ranges.get(key)
        meta["train_range"] = f"{fmt(rng[0])}-{fmt(rng[1])}" if rng else ""
        fields.append(meta)
    return {"fields": fields, "form": form or {}, "errors": errors or {}, "banner": banner, "presets": PRESETS}


# --------------------------------------------------------------------------- analysis (soil + climate)
SUGGESTIONS = {
    ("N", "low"): "Nitrogen looks low. Well-rotted compost, farmyard manure or growing a legume in rotation can help. For fertilizer amounts, follow a soil-test recommendation.",
    ("N", "high"): "Nitrogen looks high. Avoid adding more nitrogen fertilizer for now; too much gives weak, leafy growth and can wash into water. Test your soil before the next application.",
    ("P", "low"): "Phosphorus looks low. Compost or a phosphorus source recommended by your soil test can help. Phosphorus is absorbed best when soil pH is near neutral.",
    ("P", "high"): "Phosphorus looks high. Skip extra phosphorus for now; very high levels can reduce the availability of micronutrients such as zinc.",
    ("K", "low"): "Potassium looks low. Compost, returning crop residue or a potassium source advised by your soil test can help.",
    ("K", "high"): "Potassium looks high. No extra potassium is needed; very high levels can interfere with magnesium and calcium uptake.",
    ("ph", "low"): "Soil is more acidic than typical for this crop. Organic matter helps, and if a soil test confirms it, agricultural lime can raise pH slowly. Do not apply lime without a soil test.",
    ("ph", "high"): "Soil is more alkaline than typical for this crop. Organic matter helps; any sulphur or gypsum amendment should be based on a soil test, because the right choice depends on your soil.",
    ("temperature", "low"): "It is cooler than typical for this crop. Consider adjusting the sowing date to a warmer period and protecting young plants (for example with mulch).",
    ("temperature", "high"): "It is hotter than typical for this crop. Consider an earlier or later sowing date, mulching, shade for young plants, and irrigating in the cooler part of the day.",
    ("humidity", "low"): "The air is drier than typical for this crop. Mulching, regular irrigation and windbreaks reduce water stress.",
    ("humidity", "high"): "The air is more humid than typical for this crop, which raises fungal disease risk. Keep good plant spacing and airflow, avoid late-day leaf wetting and inspect plants often.",
    ("rainfall", "low"): "Rainfall is lower than typical for this crop. Plan irrigation (drip and mulching save water), consider rainwater harvesting and check water availability before sowing.",
    ("rainfall", "high"): "Rainfall is higher than typical for this crop. Make sure the field drains well (raised beds or drainage channels) and watch for root and fungal diseases.",
}


def _analyze(params, crop_name, user_inputs):
    stats = crop_stats.get(crop_name.lower(), {})
    crop_display_name = crop_display(crop_name)
    analysis = []
    for key, display_name, unit in params:
        val = user_inputs.get(key, 0.0)
        st = stats.get(key)
        status, direction = classify(val, st)
        u = f" {unit}" if unit else ""
        mean_val = st["mean"] if st else val
        if status == "Suitable":
            explanation = (f"Your {display_name.lower()} ({fmt(val)}{u}) is within the usual range "
                           f"({fmt(st['q25'])} - {fmt(st['q75'])}{u}) seen for {crop_display_name} in the dataset.")
            suggestion = "No action needed for this factor. Keep monitoring it during the season."
        elif status == "Moderate":
            side = "below" if direction == "low" else "above"
            explanation = (f"Your {display_name.lower()} ({fmt(val)}{u}) is {side} the most common range but still inside the "
                           f"limits seen for {crop_display_name} ({fmt(st['min'])} - {fmt(st['max'])}{u}).")
            suggestion = f"Slightly {side} the most common range. Not a problem by itself, but keep an eye on it."
        elif status == "Needs Attention":
            side = "lower" if direction == "low" else "higher"
            explanation = (f"Your {display_name.lower()} ({fmt(val)}{u}) is {side} than the range seen for "
                           f"{crop_display_name} in the dataset (average: {fmt(mean_val)}{u}).")
            suggestion = SUGGESTIONS.get((key, direction), "Discuss this value with a local agriculture expert.")
        else:
            explanation = f"No dataset range is available for {crop_display_name}."
            suggestion = ""
        analysis.append({
            "key": key, "name": display_name, "value": val, "unit": unit, "crop_avg": mean_val,
            "status_text": status, "status_icon": {"Suitable": "✅", "Moderate": "⚠️", "Needs Attention": "❗"}.get(status, "ℹ️"),
            "badge_class": BADGE[status], "direction": direction,
            "explanation": explanation, "suggestion": suggestion,
        })
    return analysis


def analyze_soil(crop_name, user_inputs):
    return _analyze([("N", "Nitrogen (N)", "kg/ha"), ("P", "Phosphorus (P)", "kg/ha"),
                     ("K", "Potassium (K)", "kg/ha"), ("ph", "Soil pH", "")], crop_name, user_inputs)


def analyze_climate(crop_name, user_inputs):
    return _analyze([("temperature", "Temperature", "°C"), ("humidity", "Relative Humidity", "%"),
                     ("rainfall", "Rainfall", "mm")], crop_name, user_inputs)


def get_overall_field_summary(crop_name, soil_analysis, climate_analysis):
    soil_suitable = sum(1 for s in soil_analysis if s["status_text"] == "Suitable")
    soil_attention = sum(1 for s in soil_analysis if s["status_text"] == "Needs Attention")
    if soil_attention == 0 and soil_suitable >= 3:
        soil_status, soil_badge = "Good", "suitable"
    elif soil_attention <= 1:
        soil_status, soil_badge = "Moderate", "moderate"
    else:
        soil_status, soil_badge = "Needs Attention", "attention"

    climate_suitable = sum(1 for c in climate_analysis if c["status_text"] == "Suitable")
    climate_attention = sum(1 for c in climate_analysis if c["status_text"] == "Needs Attention")
    if climate_attention == 0 and climate_suitable >= 2:
        climate_status, climate_badge = "Suitable", "suitable"
    elif climate_attention <= 1:
        climate_status, climate_badge = "Moderate", "moderate"
    else:
        climate_status, climate_badge = "Needs Attention", "attention"

    crop_display_name = crop_display(crop_name)
    everything = soil_analysis + climate_analysis
    attention = [i for i in everything if i["status_text"] == "Needs Attention"]
    monitor = [i for i in everything if i["status_text"] == "Moderate"]
    if attention:
        names = ", ".join(i["name"] for i in attention)
        summary_text = (f"Most conditions can support {crop_display_name}, but {len(attention)} factor(s) need attention: {names}. "
                        "See the suggestions below.")
    else:
        summary_text = (f"The entered conditions are consistent with conditions associated with {crop_display_name} "
                        "in the training dataset.")
    return {
        "soil_status": soil_status, "soil_badge": soil_badge,
        "climate_status": climate_status, "climate_badge": climate_badge,
        "recommended_crop": crop_display_name, "summary_text": summary_text,
        "attention_items": [{"name": i["name"], "text": i["suggestion"]} for i in attention],
        "monitor_items": [i["name"] for i in monitor],
        "ideal_count": sum(1 for i in everything if i["status_text"] == "Suitable"),
        "total_count": len(everything),
    }


def generate_simple_explanation(crop_name, user_inputs, soil_analysis, climate_analysis):
    return (f"Your soil nutrient levels (Nitrogen: {fmt(user_inputs['N'])}, Phosphorus: {fmt(user_inputs['P'])}, "
            f"Potassium: {fmt(user_inputs['K'])}), soil pH ({fmt(user_inputs['ph'])}), and climate conditions "
            f"(Temperature: {fmt(user_inputs['temperature'])}°C, Humidity: {fmt(user_inputs['humidity'])}%, "
            f"Rainfall: {fmt(user_inputs['rainfall'])} mm) were most similar to conditions associated with "
            f"{crop_display(crop_name)} in the training dataset.")


def pred_inputs(pred):
    return {"N": pred["nitrogen"], "P": pred["phosphorus"], "K": pred["potassium"],
            "temperature": pred["temperature"], "humidity": pred["humidity"],
            "ph": pred["ph"], "rainfall": pred["rainfall"]}


def run_model(values):
    """Return (primary_crop, agreement_pct, top3). Agreement is the Random Forest vote share, not a calibrated probability."""
    sample = pd.DataFrame([values], columns=FEATURES)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(sample)[0]
        classes = model.classes_
        order = sorted(range(len(proba)), key=lambda i: (-proba[i], str(classes[i])))[:3]
        top = [{"rank": r, "crop": str(classes[i]), "confidence": round(float(proba[i]) * 100, 1)}
               for r, i in enumerate(order, 1)]
        return top[0]["crop"], top[0]["confidence"], top
    crop = str(model.predict(sample)[0])
    return crop, 100.0, [{"rank": 1, "crop": crop, "confidence": 100.0}]


def explain_prediction(pred):
    return explainer.explain(pred_inputs(pred), pred["primary_crop"], crop_stats)


def build_view(pred):
    """Everything the result / analysis / insights / detail pages need, derived from a stored prediction."""
    inputs = pred_inputs(pred)
    crop = pred["primary_crop"]
    soil = analyze_soil(crop, inputs)
    climate = analyze_climate(crop, inputs)
    summary = get_overall_field_summary(crop, soil, climate)
    top = [dict(t, display=crop_display(t["crop"]), band=agreement_band(t["confidence"])) for t in pred["top_predictions"]]
    shap_result = None
    try:
        shap_result = explain_prediction(pred)
    except Exception:
        log.exception("Explanation failed for prediction %s", pred.get("id"))
    comparison = compare_crops(crop_stats, inputs, [t["crop"] for t in top]) if crop_stats else []
    return {
        "pred": pred, "crop": crop, "crop_name": crop_display(crop), "inputs": inputs,
        "agreement": pred["confidence"], "band": agreement_band(pred["confidence"]),
        "top": top, "soil": soil, "climate": climate, "summary": summary,
        "shap": shap_result, "comparison": comparison,
        "ranges": range_rows(crop_stats, inputs, crop), "warnings": range_warnings(dataset_ranges, inputs),
        "fields": FEATURE_META,
    }


def resolve_active_prediction(req_id=None):
    if req_id not in (None, ""):
        try:
            pred = database.get_prediction_by_id(int(req_id))
            if pred:
                return pred
        except (TypeError, ValueError):
            pass
    session_id = session.get("last_pred_id")
    if session_id:
        pred = database.get_prediction_by_id(session_id)
        if pred:
            return pred
    return database.get_latest_prediction()


assistant.configure(crop_stats=crop_stats, explain_fn=explain_prediction)


# --------------------------------------------------------------------------- pages
@app.route("/")
def home():
    latest = database.get_latest_prediction()
    best = None
    if comparison_data:
        deployed = comparison_data.get("deployed_model")
        best = next((r for r in comparison_data.get("results", []) if r["model"] == deployed), None)
    return render_template("home.html", latest=latest, deployed=best, n_classes=len(model.classes_),
                           shap_method=explainer.method)


@app.route("/about")
def about():
    return render_template("about.html", shap_method=explainer.method)


@app.route("/findcrop")
def findcrop():
    return render_template("index.html", **form_context())


@app.route("/evaluation")
def evaluation():
    return render_template("evaluation.html", comparison=comparison_data)


@app.route("/history")
def history():
    return render_template("history.html", predictions=database.get_all_predictions())


@app.route("/history/<int:pred_id>")
def history_detail(pred_id):
    pred = database.get_prediction_by_id(pred_id)
    if not pred:
        return redirect(url_for("history"))
    return render_template("history_detail.html", v=build_view(pred))


@app.route("/history/clear", methods=["POST"])
def history_clear():
    database.clear_all_predictions()
    session.pop("last_pred_id", None)
    return redirect(url_for("history"))


@app.route("/predict", methods=["POST"])
def predict():
    values, errors = validate_form(request.form)
    if errors:
        return render_template("index.html", **form_context(form=request.form, errors=errors)), 400
    try:
        primary_crop, agreement, top = run_model(values)
        soil = analyze_soil(primary_crop, values)
        climate = analyze_climate(primary_crop, values)
        summary = get_overall_field_summary(primary_crop, soil, climate)
        explanation = generate_simple_explanation(primary_crop, values, soil, climate)
        pred_id = database.save_prediction(
            user_inputs=values, primary_crop=primary_crop, confidence=agreement, top_predictions=top,
            soil_analysis=soil, climate_analysis=climate, field_summary=summary, explanation=explanation)
        session["last_pred_id"] = pred_id
        return redirect(url_for("result", pred_id=pred_id))   # Post/Redirect/Get: a refresh will not re-save
    except Exception:
        log.exception("Prediction failed")
        return render_template("index.html", **form_context(
            form=request.form,
            banner="Sorry, something went wrong while making the prediction. Please check your values and try again.")), 500


@app.route("/result/<int:pred_id>")
def result(pred_id):
    pred = database.get_prediction_by_id(pred_id)
    if not pred:
        return redirect(url_for("findcrop"))
    session["last_pred_id"] = pred_id
    return render_template("result.html", v=build_view(pred))


@app.route("/analysis")
def analysis():
    pred = resolve_active_prediction(request.args.get("id"))
    if not pred:
        return redirect(url_for("findcrop"))
    return render_template("analysis.html", v=build_view(pred))


@app.route("/insights")
def insights():
    pred = resolve_active_prediction(request.args.get("id"))
    if not pred:
        return redirect(url_for("findcrop"))
    return render_template("insights.html", v=build_view(pred))


# --------------------------------------------------------------------------- assistant
@app.route("/assistant")
def assistant_page():
    pred = resolve_active_prediction(request.args.get("id"))
    chat_history = database.get_chat_history(get_chat_id(), limit=30)
    return render_template("assistant.html", pred=pred, chat_history=chat_history,
                           live_ai=assistant._api_key() is not None)


@app.route("/api/assistant/chat", methods=["POST"])
def assistant_chat():
    try:
        data = request.get_json(silent=True) or {}
        message = str(data.get("message", "")).strip()
        if not message:
            return jsonify({"response": "Please type an agricultural question.", "source": "system"}), 400
        if len(message) > 1000:
            return jsonify({"response": "Please keep your question under 1000 characters.", "source": "system"}), 400
        pred = resolve_active_prediction(data.get("id"))
        chat_id = get_chat_id()
        history = database.get_chat_history(chat_id, limit=10)
        reply = assistant.get_assistant_response(message, context=pred, chat_history=history)
        database.add_chat_message(chat_id, "user", message)
        database.add_chat_message(chat_id, "assistant", reply["text"])
        return jsonify({"response": reply["text"], "source": reply["source"], "reason": reply["reason"]})
    except Exception:
        log.exception("Assistant endpoint failed")
        return jsonify({"response": "Sorry, the Agricultural Assistant is temporarily unavailable. Please try again.",
                        "source": "system"}), 500


@app.route("/api/assistant/clear", methods=["POST"])
def assistant_clear():
    database.clear_chat(get_chat_id())
    return jsonify({"status": "cleared"})


@app.route("/healthz")
def healthz():
    return jsonify({"status": "ok", "model": type(model).__name__, "classes": len(model.classes_),
                    "explainer": explainer.method, "dataset_loaded": bool(crop_stats),
                    "gemini_configured": assistant._api_key() is not None})


# --------------------------------------------------------------------------- errors
@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(405)
@app.errorhandler(413)
def client_error(err):
    return render_template("error.html", code=err.code, message=getattr(err, "description", "")), err.code


@app.errorhandler(500)
def server_error(err):
    log.exception("Unhandled server error")
    return render_template("error.html", code=500, message="Something went wrong on our side. Please try again."), 500


if __name__ == "__main__":
    # Debug mode is OFF by default. For development only: set FLASK_DEBUG=1 in your environment.
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "5000")),
            debug=os.environ.get("FLASK_DEBUG") == "1")
