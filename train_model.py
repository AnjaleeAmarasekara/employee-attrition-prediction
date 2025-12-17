# train_model.py
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# -----------------------------
# Load dataset
# -----------------------------
data = pd.read_csv("data/hr_data.csv")

# -----------------------------
# Encode categorical variables
# -----------------------------
le_attrition = LabelEncoder()
le_overtime = LabelEncoder()

data["Attrition"] = le_attrition.fit_transform(data["Attrition"])
data["OverTime"] = le_overtime.fit_transform(data["OverTime"])

# -----------------------------
# Features & Target
# -----------------------------
X = data[
    ["Age", "JobSatisfaction", "MonthlyIncome",
     "YearsAtCompany", "DistanceFromHome", "OverTime"]
]
y = data["Attrition"]

# -----------------------------
# Train/Test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# Define models & hyperparameters
# -----------------------------
models = {
    "LogisticRegression": {
        "model": LogisticRegression(max_iter=1000),
        "params": {
            "model__C": [0.01, 0.1, 1, 10]
        }
    },
    "RandomForest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_split": [2, 5]
        }
    },
    "XGBoost": {
        "model": XGBClassifier(
            eval_metric="logloss",
            use_label_encoder=False,
            random_state=42
        ),
        "params": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [3, 5],
            "model__learning_rate": [0.05, 0.1]
        }
    }
}

# -----------------------------
# Train & evaluate models
# -----------------------------
best_model = None
best_accuracy = 0

for model_name, config in models.items():

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", config["model"])
    ])

    grid = GridSearchCV(
        pipeline,
        config["params"],
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    predictions = grid.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"{model_name} Accuracy: {accuracy:.4f}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = grid.best_estimator_

# -----------------------------
# Save BEST model
# -----------------------------
joblib.dump(best_model, "models/best_attrition_model.pkl")

print("\n✅ Best model saved!")
print(f"🏆 Best Accuracy: {best_accuracy:.4f}")
