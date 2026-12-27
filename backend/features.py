"""Shared feature schema for model training and inference."""

# Names follow the original dataset. Bounds and medians are computed during training.
FEATURES = [
    ("fixed_acidity", "fixed acidity", "Fixed acidity", "Acidity"),
    ("volatile_acidity", "volatile acidity", "Volatile acidity", "Acidity"),
    ("citric_acid", "citric acid", "Citric acid", "Acidity"),
    ("ph", "pH", "pH", "Acidity"),
    ("residual_sugar", "residual sugar", "Residual sugar", "Composition"),
    ("chlorides", "chlorides", "Chlorides", "Composition"),
    ("free_sulfur_dioxide", "free sulfur dioxide", "Free sulfur dioxide", "Composition"),
    ("total_sulfur_dioxide", "total sulfur dioxide", "Total sulfur dioxide", "Composition"),
    ("density", "density", "Density", "Physical properties"),
    ("sulphates", "sulphates", "Sulphates", "Physical properties"),
    ("alcohol", "alcohol", "Alcohol", "Physical properties"),
]
KEYS = [x[0] for x in FEATURES]
COLUMNS = [x[1] for x in FEATURES]
KEY_TO_COLUMN = {x[0]: x[1] for x in FEATURES}
CSV_TO_KEY = {x[1]: x[0] for x in FEATURES}
