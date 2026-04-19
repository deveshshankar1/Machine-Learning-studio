# 🧠 ML Studio — Python Streamlit App

A full-featured machine learning studio built with Python + Streamlit.
Upload any dataset and get instant predictions, metrics, and visualizations.

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** in your browser.

---

## 📦 Features

| Feature | Details |
|---|---|
| **File Upload** | CSV, Excel (.xlsx/.xls), JSON |
| **Auto Task Detection** | Regression or Classification based on target column |
| **Models (Regression)** | Linear, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting, SVR, KNN |
| **Models (Classification)** | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVC, KNN |
| **Metrics (Regression)** | MSE, RMSE, MAE, R², MAPE |
| **Metrics (Classification)** | Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix |
| **Charts** | Histogram, Bar, Pie, Scatter, Line, Box, Violin, Heatmap, Bubble, Pair Plot |
| **Smart Suggestions** | Auto-recommends the best charts for your dataset |
| **Custom Prediction** | Enter new values and get instant predictions |

---

## 📂 Pages

1. **🏠 Overview** — Dataset shape, dtypes, missing values, statistical summary
2. **🔍 Explore Data** — Distributions, correlation heatmap, missing value analysis
3. **📊 Visualize** — 10+ interactive chart types with full controls
4. **🤖 Train & Predict** — Select target + features, choose model, train, and predict
5. **📈 Performance Metrics** — All metrics, graphs (residuals, ROC, confusion matrix, feature importance)
6. **💡 Chart Suggestions** — AI-powered chart recommendations + one-click auto plots

---

## 📋 Example Datasets to Try

- [Titanic (classification)](https://www.kaggle.com/datasets/yasserh/titanic-dataset)
- [House Prices (regression)](https://www.kaggle.com/datasets/lespin/house-prices-dataset)
- [Iris (classification)](https://www.kaggle.com/datasets/uciml/iris)
- [Boston Housing (regression)](https://www.kaggle.com/datasets/altavish/boston-housing-dataset)
