# WineIQ | Wine Quality Prediction

WineIQ upgrades the original Wine-Quality-Prediction notebook into a responsive full-stack application that predicts a binary red-wine quality class based on 11 chemical measurements.

**Educational scope:** Good rating means original quality score ≥ 6; lower rating means score < 6. This is a prediction of a dataset-defined rating category, not an exact quality score, sensory evaluation, safety certification, or consumption recommendation. The reported probabilities are uncalibrated model estimates, not guaranteed confidence.

## Features

- React, Vite and Tailwind CSS frontend with single-sample quality prediction and estimated class probability.
- FastAPI backend with full feature validation and model readiness checks.
- Bulk CSV predictions (up to 500 rows / 1 MB per batch), sample template and batch-result export.
- Local sensitivity: substitute each field's dataset median one at a time and observe the change in good-rating probability; this is not SHAP or causal importance.
- Dataset insights: original quality distribution, deduplicated target counts, measurement ranges and Pearson correlations.
- Reproducible model comparison and holdout confusion matrix.
- SQLite prediction history, pagination, class filter on displayed page, detail view, deletion and CSV export.
- Docker configuration, automated API and browser tests, and built frontend service.

## Structure

```text
Wine-Quality-Prediction/
├── backend/
│   ├── app.py
│   ├── db.py
│   ├── features.py
│   ├── train.py
│   ├── requirements.txt
│   ├── artifacts/            # Generated model and metrics (not committed)
│   └── runtime/              # Generated SQLite history (not committed)
├── frontend/
│   ├── src/
│   │   ├── main.jsx
│   │   └── styles.css
│   ├── package.json
│   ├── package-lock.json
│   ├── index.html
│   └── vite.config.js
├── tests/
│   ├── test_api.py
│   └── browser_smoke.py
├── WineQuality.ipynb          # Corrected notebook preserved
├── winequality-red.csv        # Original CSV unchanged
├── requirements.txt           # Original notebook dependencies
├── requirements-ann.txt       # Optional notebook Keras/TensorFlow
├── Dockerfile
└── README.md
```

## Local setup (Windows PowerShell)

Prerequisites: **Python 3.12**, **Node.js 22 or newer**, and Git. Run commands in the repository root. If the upgrade pull request has not been merged yet, check out its feature branch.

```powershell
git clone https://github.com/manvigarg11/Wine-Quality-Prediction.git
cd Wine-Quality-Prediction
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
.\.venv\Scripts\python.exe -m backend.train
```

Training writes `backend/artifacts/bundle.joblib` and `metrics.json`. Only load the locally generated bundle that you trust. If scikit-learn changes, regenerate it.

### Backend (terminal 1)

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --reload --port 8000
```

API documentation: http://127.0.0.1:8000/docs

### Frontend (terminal 2)

```powershell
cd frontend
npm ci
npm run dev
```

Open **http://localhost:5173**. Vite proxies `/api` requests to port 8000.

For macOS/Linux, use `python3.12 -m venv .venv` and `.venv/bin/python` instead of the Windows executable paths.

### Single-server production build (local use)

```powershell
cd frontend
npm ci
npm run build
cd ..
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --port 8000
```

Open **http://127.0.0.1:8000**. Restart the backend once the frontend build exists.

### Docker (optional, not runtime-tested)

```bash
docker build -t wineiq .
docker run --rm -p 127.0.0.1:8000:8000 -v wineiq-history:/app/data wineiq
```

The Docker build trains the model and compiles the app. The volume persists local prediction history.

## API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /api/health | Model readiness |
| GET | /api/overview | Input schema, dataset and evaluation metrics |
| POST | /api/predict | Evaluate and save one sample |
| POST | /api/bulk | Evaluate CSV rows; save all valid predictions atomically |
| GET | /api/template.csv | Download example bulk CSV |
| GET | /api/history?limit=100&offset=0 | Paginated history |
| DELETE | /api/history/{id} | Delete a record |
| GET | /api/history.csv | Download all history |

Example single prediction body:

```json
{
  "features": {
    "fixed_acidity": 7.4,
    "volatile_acidity": 0.7,
    "citric_acid": 0.0,
    "ph": 3.51,
    "residual_sugar": 1.9,
    "chlorides": 0.076,
    "free_sulfur_dioxide": 11,
    "total_sulfur_dioxide": 34,
    "density": 0.9978,
    "sulphates": 0.56,
    "alcohol": 9.4
  }
}
```

Use the dataset's measurement units. The API requires all 11 finite numeric properties within observed bounds, and rejects unexpected/missing fields. Bulk input accepts the original comma-separated chemical column names (including the case-sensitive `pH`). An optional `quality` column is ignored. An invalid row rejects the entire batch; predictions are not partially saved.

## Training and evaluation

The original CSV has 1,599 samples and 11 features. Remove 240 exact duplicates, retaining 1,359 modeling rows. Group data by the full input feature vector, stratify into an approximately 75/25 holdout (1,019 training and 340 test rows), and use five-fold group-aware cross-validation on the training set. Select the model by mean CV balanced accuracy (mean recall across both classes), then evaluate on the independent holdout. Refit the selected model on all modeling samples for serving only after evaluation.

The original corrected notebook retains its broader model experiments, including the optional ANN. The deployable pipeline compares a majority baseline, logistic regression, random forest and gradient boosting:

| Model | CV balanced accuracy | Holdout accuracy | Holdout balanced accuracy | F1 (good) | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 50.00% | 52.94% | 50.00% | 0.6923 | 0.5000 |
| Logistic regression | 73.81% | 72.06% | 71.98% | 0.7354 | 0.8084 |
| Random forest (selected) | 74.69% | 76.18% | 76.04% | 0.7769 | 0.8319 |
| Gradient boosting | 74.32% | 73.82% | 73.58% | 0.7588 | 0.8208 |

Verified with Python 3.12 and scikit-learn 1.8.0. The Random Forest holdout confusion matrix is `[[118, 42], [39, 141]]`, where rows are actual and columns predicted, ordered lower/good. The frontend reads actual metrics from the trained model bundle. Different training settings and dependency versions may change the results, and earlier notebook outputs are not directly comparable.

## Original notebook

To run the preserved notebook separately, install the root dependencies instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Optional Keras/TensorFlow experiment: install `requirements-ann.txt`. It is not part of the API.

## Tests

After training:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The six API tests cover model readiness, predictions and persistence, invalid features, complete CSV batches, validation atomicity and limits, and missing models. The frontend builds using `npm run build`.

### Optional browser smoke test

Install Playwright and Chromium separately, build the frontend, and run using a disposable database:

```powershell
.\.venv\Scripts\python.exe -m pip install playwright
.\.venv\Scripts\python.exe -m playwright install chromium
$env:WINEIQ_DB = "backend/runtime/ui-test.sqlite3"
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --port 8000
```

In a separate terminal:

```powershell
.\.venv\Scripts\python.exe tests/browser_smoke.py
```

Set `WINEIQ_TEST_BASE_URL` for another local URL and `WINEIQ_TEST_BROWSER` for an existing Chromium binary. The test exercises a single prediction, template download, batch predictions, batch export, analytics navigation, history details/export/deletion and mobile overflow. It deletes only the test predictions it creates.

## Limitations

This project is a **local single-user educational prototype**. There is no user authentication or access control; anyone who can access the API can access or delete the history. Add authentication, authorization, HTTPS, rate limits and database backups before public deployment. Model probabilities have not been calibrated; the sensitivity analysis is illustrative. Results are not reliable for wines outside the training distribution. The included Docker configuration was not executed in the testing environment.
