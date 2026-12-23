# AgriSenceAI — Explainable AI-Powered Agricultural Decision Support System

Crop recommendation (Random Forest) + SHAP explanations + soil/climate analysis + agricultural assistant (Gemini with offline fallback). Flask, SQLite, plain HTML/CSS/JS.

## Features
- Crop recommendation with **top-3 crops** and **model agreement** (share of the 100 decision trees — *not* a calibrated probability)
- **SHAP explanations** (`TreeExplainer`) with positive/negative contributions and farmer-friendly text; automatic, clearly-labelled occlusion fallback if SHAP can't be installed
- Crop comparison, soil health (N, P, K, pH) and climate (temperature, humidity, rainfall) analysis with suggestions and "areas requiring attention"
- Prediction history + details, visual insights, model evaluation (5 classifiers, hold-out + 5-fold CV)
- Assistant: Gemini API (key from `.env` only) + offline knowledge base, conversation memory stored server-side, safety guard for medical/financial/political/unsafe requests
- Input validation (client + server), CSRF protection, debug off by default, logging to `logs/agrisense.log`

## Install and run (Windows)
Requires Python 3.10–3.13.
```bat
cd AgriSenceAI
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python app.py
```
Open http://127.0.0.1:5000

Edit `.env`: set `FLASK_SECRET_KEY` (generate: `python -c "import secrets; print(secrets.token_hex(32))"`) and optionally `LLM_API_KEY` (Gemini key from https://aistudio.google.com/apikey). Without a key the assistant runs fully offline. Default model is `gemini-3.8-flash` (change with `LLM_MODEL`; fallbacks are tried automatically if a model is unavailable).

**Never share or commit `.env`.** If a key was ever shared (e.g. uploaded in a chat), revoke it and create a new one.

## Useful commands
```bat
python train_models.py                  :: retrain, regenerate model.pkl + static/model_comparison.*
python -m unittest discover -s tests -v :: run the automated tests (42)
```
`model.pkl` is retrained automatically at startup if it is missing or was saved by an incompatible scikit-learn version.
To keep your old history, copy your existing `predictions.db` into this folder (the table format is unchanged).

## Project structure
```
app.py            Flask routes, validation, soil/climate analysis, CSRF, logging
explain.py        SHAP explainer, crop comparison, range helpers
assistant.py      Gemini integration + offline engine + safety guard
knowledge_base.py Offline agricultural knowledge
database.py       SQLite (predictions + chat history)
train_models.py   Model training/comparison
dataset/          Crop_recommendation.csv
templates/ static/ tests/
```

## Dataset
`dataset/Crop_recommendation.csv` (2200 rows, 22 crops) is the public Crop Recommendation dataset. It was not in the uploaded files; it was downloaded from a public GitHub copy and verified against your notebook (shape and every `describe()` statistic match). Check the dataset's license before redistributing.

## Known limitations
- Dataset is clean/balanced; very high accuracy does not guarantee real-field accuracy. The model sees only 7 inputs.
- The dataset does not define N/P/K units precisely; the app labels them kg/ha as the original project did.
- SHAP explains the model, not real-world cause and effect.
- The Gemini integration is covered by tests with a mocked HTTP layer; it has not been run against the live API by the developer of this package. Check it with your own key.
- Advisory only — not a replacement for soil laboratory testing or local agricultural advice.
