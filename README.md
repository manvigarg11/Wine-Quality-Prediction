# Wine Quality Prediction

A Python machine-learning project for predicting whether a red wine's quality rating is **6 or higher** (good quality) or below 6 (lower quality), based on 11 physicochemical features. The threshold is the same as in the original project.

## Repository structure

| File | Purpose |
| --- | --- |
| `WineQuality.ipynb` | Exploratory analysis, preprocessing, model training and evaluation |
| `winequality-red.csv` | Original 1,599-row red wine dataset |
| `requirements.txt` | Core notebook and scikit-learn dependencies |
| `requirements-ann.txt` | Optional TensorFlow/Keras dependencies for the ANN |

## Run locally (Windows PowerShell)

Tested with Python 3.12. Use Python 3.11 or 3.12 for the documented setup. Run these commands in the repository root:

```powershell
git clone https://github.com/manvigarg11/Wine-Quality-Prediction.git
cd Wine-Quality-Prediction
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Open `WineQuality.ipynb` in JupyterLab and select **Run All Cells**. Keep the CSV beside the notebook. If your Python launcher is unavailable, use `python -m venv .venv` with Python 3.11/3.12.

For the optional artificial neural network, install TensorFlow before launching JupyterLab (or restart the kernel afterward):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ann.txt
```

Without TensorFlow the ANN cell prints a skip message; the core analysis and scikit-learn models still run.

## Models

- Majority-class baseline
- Logistic Regression
- Stochastic Gradient Descent (SGD)
- Support Vector Classifier (SVC), including a tuned variant
- Decision Tree
- Random Forest
- Multi-Layer Perceptron (MLP)
- Optional Keras Artificial Neural Network (ANN)

## Evaluation methodology

The notebook uses all 11 input features. It removes exact duplicate rows from the modeling dataset and splits observations by identical feature vectors, keeping each group together. The holdout is approximately 25% of the deduplicated dataset. Group-aware stratified cross-validation and SVC tuning use only the training split. Models requiring scaling use scikit-learn pipelines; the ANN fits its scaler on training data only.

The notebook reports training-fold CV accuracy and variability, holdout accuracy, F1 for the good-quality class, classification reports and confusion matrices for the scikit-learn models. The tuned SVC's reported CV is nested; the optional ANN reports holdout metrics only. Model selection is based on training CV, not holdout accuracy. The notebook generates plots and a comparison table from a fresh run. Earlier stored accuracy figures are not directly comparable because the original notebook used different splits, retained duplicates and fitted scaling separately on the test set.

## Dataset and scope

The CSV contains 1,599 original rows, 11 input features and one quality score. The notebook reports original data quality and distribution before modeling. The prediction is an educational classification experiment, not a guarantee of product quality or a substitute for laboratory assessment.

## Validation of this update

The core notebook code cells ran successfully using Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, seaborn 0.13.2 and Matplotlib 3.10.8. The optional TensorFlow/Keras section was not executed because TensorFlow was unavailable in that environment. After removing 240 exact duplicate rows, this run used 1,019 training and 340 held-out samples. Random Forest achieved 75.67% mean training CV accuracy and 75.29% holdout accuracy; results may vary with dependency versions. The MLP recorded 75.88% holdout accuracy, but was not selected on the basis of the test set.
