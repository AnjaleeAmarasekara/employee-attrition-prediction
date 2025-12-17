from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

app = Flask(__name__)

# Load trained ML model
model = joblib.load("models/best_attrition_model.pkl")

# Load dataset for dashboard
df = pd.read_csv("data/hr_data.csv")

# Chart directory
CHART_DIR = "static/charts"
os.makedirs(CHART_DIR, exist_ok=True)

# -----------------------------
# HOME PAGE
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")

# -----------------------------
# PREDICTION WITH RISK SCORE
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        form = request.form

        features = np.array([[  
            float(form["Age"]),
            float(form["JobSatisfaction"]),
            float(form["MonthlyIncome"]),
            float(form["YearsAtCompany"]),
            float(form["DistanceFromHome"]),
            float(form["OverTime"])
        ]])

        # Probability prediction
        prob = model.predict_proba(features)[0][1]
        risk_percent = round(prob * 100, 2)

        # Risk category
        if risk_percent < 40:
            risk_level = "Low"
            risk_color = "green"
        elif risk_percent < 70:
            risk_level = "Medium"
            risk_color = "orange"
        else:
            risk_level = "High"
            risk_color = "red"

        prediction_text = "Prediction Successful"

        return render_template(
            "index.html",
            prediction_text=prediction_text,
            risk_percent=risk_percent,
            risk_level=risk_level,
            risk_color=risk_color
        )

    except Exception as e:
        return render_template("index.html", error_message=str(e))

# -----------------------------
# DASHBOARD PAGE
# -----------------------------
@app.route("/dashboard")
def dashboard():

    charts = []

    # 1️⃣ Attrition Count
    plt.figure()
    sns.countplot(x="Attrition", data=df)
    plt.title("Attrition Count")
    p1 = f"{CHART_DIR}/attrition_count.png"
    plt.savefig(p1); plt.close()
    charts.append(p1)

    # 2️⃣ Job Satisfaction vs Attrition
    plt.figure()
    sns.boxplot(x="Attrition", y="JobSatisfaction", data=df)
    plt.title("Job Satisfaction vs Attrition")
    p2 = f"{CHART_DIR}/job_satisfaction.png"
    plt.savefig(p2); plt.close()
    charts.append(p2)

    # 3️⃣ Monthly Income vs Attrition
    plt.figure()
    sns.boxplot(x="Attrition", y="MonthlyIncome", data=df)
    plt.title("Monthly Income vs Attrition")
    p3 = f"{CHART_DIR}/income.png"
    plt.savefig(p3); plt.close()
    charts.append(p3)

    # 4️⃣ Years at Company vs Attrition
    plt.figure()
    sns.boxplot(x="Attrition", y="YearsAtCompany", data=df)
    plt.title("Years at Company vs Attrition")
    p4 = f"{CHART_DIR}/years.png"
    plt.savefig(p4); plt.close()
    charts.append(p4)

    # 5️⃣ OverTime vs Attrition
    plt.figure()
    sns.countplot(x="OverTime", hue="Attrition", data=df)
    plt.title("OverTime vs Attrition")
    p5 = f"{CHART_DIR}/overtime.png"
    plt.savefig(p5); plt.close()
    charts.append(p5)

    # 6️⃣ Clean Correlation Heatmap
    plt.figure(figsize=(10, 8))
    corr = df.select_dtypes(include=["number"]).corr()
    sns.heatmap(corr, cmap="coolwarm", annot=False, linewidths=0.5)
    plt.title("Feature Correlation Heatmap")
    p6 = f"{CHART_DIR}/correlation.png"
    plt.tight_layout()
    plt.savefig(p6)
    plt.close()
    charts.append(p6)

    return render_template("dashboard.html", charts=charts)

if __name__ == "__main__":
    app.run(debug=True)
