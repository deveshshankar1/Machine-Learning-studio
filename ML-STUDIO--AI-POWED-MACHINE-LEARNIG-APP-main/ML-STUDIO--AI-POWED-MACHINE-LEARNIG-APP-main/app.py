import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                               GradientBoostingRegressor, GradientBoostingClassifier)
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_score, recall_score, f1_score
)

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ML Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2rem; font-weight: 700; color: #1a73e8;
        padding-bottom: 0.3rem; border-bottom: 3px solid #1a73e8;
        margin-bottom: 1.2rem;
    }
    .metric-box {
        background: #f0f4ff; border-radius: 10px; padding: 14px 18px;
        border-left: 4px solid #1a73e8; margin-bottom: 10px;
    }
    .metric-label { font-size: 0.75rem; color: #555; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-value { font-size: 1.6rem; font-weight: 700; color: #1a1a2e; }
    .section-header {
        font-size: 1.1rem; font-weight: 600; color: #333;
        border-left: 4px solid #1a73e8; padding-left: 10px;
        margin: 1.2rem 0 0.8rem;
    }
    .stButton > button {
        background: #1a73e8; color: white; border: none;
        border-radius: 8px; padding: 0.5rem 1.5rem;
        font-weight: 600; transition: all 0.2s;
    }
    .stButton > button:hover { background: #1558b0; transform: translateY(-1px); }
    .suggest-box {
        background: #e8f5e9; border-radius: 8px; padding: 12px 16px;
        border-left: 4px solid #34a853; margin: 8px 0;
        font-size: 0.9rem;
    }
    .warn-box {
        background: #fff8e1; border-radius: 8px; padding: 12px 16px;
        border-left: 4px solid #fbbc04; margin: 8px 0;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

@st.cache_data
def load_data(uploaded_file):
    if uploaded_file is None:
        return None

    try:
        name = uploaded_file.name.lower()

        if name.endswith(".csv"):
            return pd.read_csv(uploaded_file)

        elif name.endswith((".xlsx", ".xls")):
            return pd.read_excel(uploaded_file)

        elif name.endswith(".json"):
            return pd.read_json(uploaded_file)

        else:
            st.error("Unsupported file type")
            return None

    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None


def detect_column_types(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    return numeric_cols, categorical_cols


def suggest_charts(df, numeric_cols, categorical_cols):
    suggestions = []
    n_num = len(numeric_cols)
    n_cat = len(categorical_cols)

    if n_num >= 2:
        suggestions.append(("📈 Correlation Heatmap", "Strong for finding linear relationships between numeric features."))
        suggestions.append(("🔵 Scatter Plot", "Great for visualizing relationship between two numeric variables."))
    if n_num >= 1:
        suggestions.append(("📊 Histogram", "Ideal for understanding the distribution of any numeric column."))
        suggestions.append(("📦 Box Plot", "Best for spotting outliers and comparing distributions."))
    if n_cat >= 1 and n_num >= 1:
        suggestions.append(("📊 Bar Chart", "Perfect for comparing averages across categories."))
        suggestions.append(("🥧 Pie Chart", "Useful for showing proportions of a categorical column."))
    if n_num >= 1:
        suggestions.append(("🎻 Violin Plot", "Combines box plot + density — great for distribution shape."))
    if n_num >= 3:
        suggestions.append(("🫧 Bubble Chart", "Encodes a 3rd numeric variable as bubble size."))
    return suggestions


def preprocess(df, target_col, feature_cols):
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    le_dict = {}
    for col in X.select_dtypes(include=["object", "category"]).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        le_dict[col] = le
    if y.dtype == "object" or str(y.dtype) == "category":
        le_y = LabelEncoder()
        y = le_y.fit_transform(y.astype(str))
        task = "classification"
    else:
        task = "regression"
    X = X.fillna(X.median(numeric_only=True))
    return X, y, task, le_dict


def get_models(task):
    if task == "regression":
        return {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(),
            "Lasso Regression": Lasso(),
            "Decision Tree": DecisionTreeRegressor(random_state=42),
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
            "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
            "SVR": SVR(),
            "KNN": KNeighborsRegressor(),
        }
    else:
        return {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
            "SVC": SVC(probability=True, random_state=42),
            "KNN": KNeighborsClassifier(),
        }


def regression_metrics(y_true, y_pred):
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-10))) * 100
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R² Score": r2, "MAPE (%)": mape}


def classification_metrics(y_true, y_pred, y_prob=None):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    d = {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1 Score": f1}
    if y_prob is not None:
        try:
            classes = np.unique(y_true)
            if len(classes) == 2:
                d["ROC-AUC"] = roc_auc_score(y_true, y_prob[:, 1])
            else:
                d["ROC-AUC (OvR)"] = roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")
        except Exception:
            pass
    return d


# ═══════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=70)
    st.markdown("## 🧠 ML Studio")
    st.caption("Upload → Explore → Predict → Visualize")
    st.divider()

    uploaded_file = st.file_uploader(
        "Upload Dataset", type=["csv", "xlsx", "xls", "json"],
        help="Supports CSV, Excel, and JSON"
    )

    st.divider()
    st.markdown("**Pages**")
    page = st.radio("Page", [
        "🏠 Overview",
        "🔍 Explore Data",
        "📊 Visualize",
        "🤖 Train & Predict",
        "📈 Performance Metrics",
        "💡 Chart Suggestions"
    ], label_visibility="collapsed")


# ═══════════════════════════════════════════════════════════════════════════
#  NO FILE UPLOADED
# ═══════════════════════════════════════════════════════════════════════════

if uploaded_file is None:
    st.markdown('<div class="main-header">🧠 ML Studio — AI-Powered Machine Learning App</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**📁 Step 1**\nUpload your CSV / Excel / JSON dataset from the sidebar.")
    with col2:
        st.info("**🔍 Step 2**\nExplore data stats, distributions, and correlations.")
    with col3:
        st.info("**🤖 Step 3**\nTrain ML models, predict, and view full performance metrics.")

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Models Available", "14")
    c2.metric("Chart Types", "10+")
    c3.metric("Metrics Computed", "10+")
    c4.metric("File Formats", "CSV / XLS / JSON")
    st.stop()


# ═══════════════════════════════════════════════════════════════════════════
#  LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════

if uploaded_file is None:
    st.stop()

df = load_data(uploaded_file)

if df is None:
    st.error("File not loaded properly. Please upload a valid CSV/Excel/JSON file.")
    st.stop()

# optional (only for debugging)
# st.write(df)

numeric_cols, categorical_cols = detect_column_types(df)

# Session state for trained model
if "model_trained" not in st.session_state:
    st.session_state.model_trained = False


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════

if page == "🏠 Overview":
    st.markdown('<div class="main-header">🏠 Dataset Overview</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Numeric Features", len(numeric_cols))
    c4.metric("Categorical Features", len(categorical_cols))

    st.markdown('<div class="section-header">First 20 Rows</div>', unsafe_allow_html=True)
    st.dataframe(df.head(20), use_container_width=True)

    st.markdown('<div class="section-header">Data Types & Missing Values</div>', unsafe_allow_html=True)
    info_df = pd.DataFrame({
        "Column": df.columns,
        "Type": df.dtypes.values,
        "Non-Null Count": df.notnull().sum().values,
        "Missing": df.isnull().sum().values,
        "Missing %": (df.isnull().sum().values / len(df) * 100).round(2),
        "Unique Values": df.nunique().values,
    })
    st.dataframe(info_df, use_container_width=True)

    if numeric_cols:
        st.markdown('<div class="section-header">Statistical Summary</div>', unsafe_allow_html=True)
        st.dataframe(df[numeric_cols].describe().round(3), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: EXPLORE DATA
# ═══════════════════════════════════════════════════════════════════════════

elif page == "🔍 Explore Data":
    st.markdown('<div class="main-header">🔍 Explore Data</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📊 Distributions", "🔗 Correlations", "🧹 Missing Values"])

    with tab1:
        if numeric_cols:
            col = st.selectbox("Select column", numeric_cols)
            fig = make_subplots(rows=1, cols=2, subplot_titles=["Histogram", "Box Plot"])
            fig.add_trace(go.Histogram(x=df[col], name=col, marker_color="#1a73e8"), row=1, col=1)
            fig.add_trace(go.Box(y=df[col], name=col, marker_color="#34a853"), row=1, col=2)
            fig.update_layout(height=400, showlegend=False, title_text=f"Distribution of '{col}'")
            st.plotly_chart(fig, use_container_width=True)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Mean",   f"{df[col].mean():.3f}")
            c2.metric("Median", f"{df[col].median():.3f}")
            c3.metric("Std Dev",f"{df[col].std():.3f}")
            c4.metric("Skew",   f"{df[col].skew():.3f}")
        else:
            st.warning("No numeric columns found.")

    with tab2:
        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr()
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                            title="Correlation Heatmap", aspect="auto",
                            color_continuous_midpoint=0)
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)

            st.markdown('<div class="section-header">Top Correlations</div>', unsafe_allow_html=True)
            corr_pairs = (corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
                          .stack().reset_index())
            corr_pairs.columns = ["Feature A", "Feature B", "Correlation"]
            corr_pairs["Abs"] = corr_pairs["Correlation"].abs()
            corr_pairs = corr_pairs.sort_values("Abs", ascending=False).drop("Abs", axis=1)
            st.dataframe(corr_pairs.head(20), use_container_width=True)
        else:
            st.warning("Need at least 2 numeric columns for correlation analysis.")

    with tab3:
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if len(missing) > 0:
            fig = px.bar(x=missing.index, y=missing.values,
                         labels={"x": "Column", "y": "Missing Count"},
                         title="Missing Values per Column",
                         color=missing.values, color_continuous_scale="Reds")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("✅ No missing values found in the dataset!")


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: VISUALIZE
# ═══════════════════════════════════════════════════════════════════════════

elif page == "📊 Visualize":
    st.markdown('<div class="main-header">📊 Visualize Anything</div>', unsafe_allow_html=True)

    chart_type = st.selectbox("Select Chart Type", [
        "Histogram", "Bar Chart", "Pie Chart", "Scatter Plot",
        "Line Chart", "Box Plot", "Violin Plot", "Heatmap",
        "Bubble Chart", "Pair Plot"
    ])

    # ── Histogram ──────────────────────────────────────────────────────────
    if chart_type == "Histogram":
        col = st.selectbox("Column", numeric_cols)
        bins = st.slider("Bins", 5, 100, 30)
        fig = px.histogram(df, x=col, nbins=bins, title=f"Histogram of {col}",
                           color_discrete_sequence=["#1a73e8"])
        fig.update_layout(bargap=0.05)
        st.plotly_chart(fig, use_container_width=True)

    # ── Bar Chart ──────────────────────────────────────────────────────────
    elif chart_type == "Bar Chart":
        if categorical_cols and numeric_cols:
            x_col = st.selectbox("Category (X)", categorical_cols)
            y_col = st.selectbox("Value (Y)", numeric_cols)
            agg   = st.selectbox("Aggregation", ["mean", "sum", "count", "median", "max", "min"])
            grp   = df.groupby(x_col)[y_col].agg(agg).reset_index().sort_values(y_col, ascending=False)
            fig   = px.bar(grp, x=x_col, y=y_col, title=f"{agg.title()} of {y_col} by {x_col}",
                           color=y_col, color_continuous_scale="Blues")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Need at least one categorical and one numeric column.")

    # ── Pie Chart ──────────────────────────────────────────────────────────
    elif chart_type == "Pie Chart":
        if categorical_cols:
            col = st.selectbox("Category column", categorical_cols)
            vc  = df[col].value_counts().head(15)
            fig = px.pie(values=vc.values, names=vc.index,
                         title=f"Distribution of {col}", hole=0.35)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No categorical columns found.")

    # ── Scatter Plot ───────────────────────────────────────────────────────
    elif chart_type == "Scatter Plot":
        if len(numeric_cols) >= 2:
            x_col  = st.selectbox("X axis", numeric_cols, index=0)
            y_col  = st.selectbox("Y axis", numeric_cols, index=min(1, len(numeric_cols)-1))
            color  = st.selectbox("Color by (optional)", ["None"] + categorical_cols + numeric_cols)
            trendl = st.checkbox("Add Trendline", value=True)
            kwargs = {"trendline": "ols"} if trendl else {}
            if color != "None":
                kwargs["color"] = color
            fig = px.scatter(df, x=x_col, y=y_col,
                             title=f"{x_col} vs {y_col}", **kwargs)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Need at least 2 numeric columns.")

    # ── Line Chart ─────────────────────────────────────────────────────────
    elif chart_type == "Line Chart":
        x_col = st.selectbox("X axis", df.columns.tolist())
        y_cols = st.multiselect("Y axis (can select multiple)", numeric_cols, default=numeric_cols[:1])
        if y_cols:
            fig = px.line(df, x=x_col, y=y_cols, title=f"Line Chart: {', '.join(y_cols)}")
            st.plotly_chart(fig, use_container_width=True)

    # ── Box Plot ───────────────────────────────────────────────────────────
    elif chart_type == "Box Plot":
        y_col = st.selectbox("Numeric column", numeric_cols)
        group = st.selectbox("Group by (optional)", ["None"] + categorical_cols)
        if group == "None":
            fig = px.box(df, y=y_col, title=f"Box Plot of {y_col}",
                         color_discrete_sequence=["#1a73e8"])
        else:
            fig = px.box(df, x=group, y=y_col, title=f"{y_col} by {group}", color=group)
        st.plotly_chart(fig, use_container_width=True)

    # ── Violin Plot ────────────────────────────────────────────────────────
    elif chart_type == "Violin Plot":
        y_col = st.selectbox("Numeric column", numeric_cols)
        group = st.selectbox("Group by (optional)", ["None"] + categorical_cols)
        if group == "None":
            fig = px.violin(df, y=y_col, box=True, points="all",
                            title=f"Violin Plot of {y_col}",
                            color_discrete_sequence=["#1a73e8"])
        else:
            fig = px.violin(df, x=group, y=y_col, box=True,
                            title=f"{y_col} by {group}", color=group)
        st.plotly_chart(fig, use_container_width=True)

    # ── Heatmap ────────────────────────────────────────────────────────────
    elif chart_type == "Heatmap":
        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr()
            fig  = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                             title="Correlation Heatmap", aspect="auto",
                             color_continuous_midpoint=0)
            fig.update_layout(height=550)
            st.plotly_chart(fig, use_container_width=True)

    # ── Bubble Chart ───────────────────────────────────────────────────────
    elif chart_type == "Bubble Chart":
        if len(numeric_cols) >= 3:
            x_col = st.selectbox("X axis", numeric_cols, index=0)
            y_col = st.selectbox("Y axis", numeric_cols, index=1)
            s_col = st.selectbox("Bubble size", numeric_cols, index=2)
            color = st.selectbox("Color by", ["None"] + categorical_cols)
            kwargs = {"color": color} if color != "None" else {}
            fig = px.scatter(df, x=x_col, y=y_col, size=s_col,
                             title=f"Bubble Chart: {x_col} vs {y_col} (size={s_col})",
                             size_max=40, **kwargs)
            st.plotly_chart(fig, use_container_width=True)

    # ── Pair Plot ──────────────────────────────────────────────────────────
    elif chart_type == "Pair Plot":
        cols = st.multiselect("Select columns (max 5)", numeric_cols, default=numeric_cols[:min(4, len(numeric_cols))])
        if len(cols) >= 2:
            color = st.selectbox("Color by", ["None"] + categorical_cols)
            kwargs = {"color": color} if color != "None" else {}
            fig = px.scatter_matrix(df, dimensions=cols, title="Pair Plot", **kwargs)
            fig.update_layout(height=600)
            st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: TRAIN & PREDICT
# ═══════════════════════════════════════════════════════════════════════════

elif page == "🤖 Train & Predict":
    st.markdown('<div class="main-header">🤖 Train & Predict</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown('<div class="section-header">Configuration</div>', unsafe_allow_html=True)
        target_col   = st.selectbox("🎯 Target column", df.columns.tolist())
        feature_cols = st.multiselect(
            "📋 Feature columns",
            [c for c in df.columns if c != target_col],
            default=[c for c in df.columns if c != target_col]
        )
        test_size    = st.slider("Test size (%)", 10, 40, 20)
        scale_feats  = st.checkbox("Scale features (StandardScaler)", value=True)

    with col2:
        st.markdown('<div class="section-header">Choose Model</div>', unsafe_allow_html=True)

        if not feature_cols:
            st.warning("Please select at least one feature column.")
            st.stop()

        X, y, task, _ = preprocess(df, target_col, feature_cols)
        models        = get_models(task)
        task_label    = "🔵 Regression" if task == "regression" else "🟢 Classification"
        st.info(f"Detected task: **{task_label}** — Target: `{target_col}`")

        model_name = st.selectbox("Select Model", list(models.keys()))

    if st.button("🚀 Train Model", use_container_width=True):
        with st.spinner("Training model…"):
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size / 100, random_state=42
            )
            if scale_feats:
                scaler  = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_test  = scaler.transform(X_test)
                st.session_state.scaler = scaler
            else:
                st.session_state.scaler = None

            model = models[model_name]
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            # Save to session
            st.session_state.model        = model
            st.session_state.X_test       = X_test
            st.session_state.y_test       = y_test
            st.session_state.y_pred       = y_pred
            st.session_state.task         = task
            st.session_state.model_name   = model_name
            st.session_state.feature_cols = feature_cols
            st.session_state.target_col   = target_col
            st.session_state.model_trained= True
            st.session_state.X_df         = X   # save original X for feature names

            if task == "classification" and hasattr(model, "predict_proba"):
                st.session_state.y_prob = model.predict_proba(X_test)
            else:
                st.session_state.y_prob = None

        st.success(f"✅ {model_name} trained successfully!")

    # ── Prediction on custom input ─────────────────────────────────────────
    if st.session_state.model_trained:
        st.markdown('<div class="section-header">🔮 Predict on New Input</div>', unsafe_allow_html=True)
        st.caption("Enter values for each feature to get a prediction.")
        input_data = {}
        cols = st.columns(min(4, len(st.session_state.feature_cols)))
        for i, fc in enumerate(st.session_state.feature_cols):
            with cols[i % len(cols)]:
                if df[fc].dtype in [np.float64, np.int64, np.float32, np.int32]:
                    input_data[fc] = st.number_input(fc, value=float(df[fc].median()))
                else:
                    options = df[fc].dropna().unique().tolist()
                    input_data[fc] = st.selectbox(fc, options)

        if st.button("🔮 Predict", use_container_width=True):
            inp_df = pd.DataFrame([input_data])
            for col in inp_df.select_dtypes(include=["object"]).columns:
                le = LabelEncoder()
                le.fit(df[col].astype(str))
                inp_df[col] = le.transform(inp_df[col].astype(str))
            if st.session_state.scaler:
                inp_arr = st.session_state.scaler.transform(inp_df)
            else:
                inp_arr = inp_df.values
            pred = st.session_state.model.predict(inp_arr)[0]
            if isinstance(pred, (float, np.floating)):
                pred_value = f"{pred:.4f}"
            else:
                pred_value = str(pred)
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-label">Predicted {st.session_state.target_col}</div>
                <div class="metric-value">{pred_value}</div>
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: PERFORMANCE METRICS
# ═══════════════════════════════════════════════════════════════════════════

elif page == "📈 Performance Metrics":
    st.markdown('<div class="main-header">📈 Performance Metrics</div>', unsafe_allow_html=True)

    if not st.session_state.model_trained:
        st.warning("⚠️ Please train a model first in the **🤖 Train & Predict** page.")
        st.stop()

    task      = st.session_state.task
    y_test    = st.session_state.y_test
    y_pred    = st.session_state.y_pred
    y_prob    = st.session_state.y_prob
    model_name= st.session_state.model_name

    st.info(f"Model: **{model_name}** | Task: **{task.title()}**")

    # ── Regression ────────────────────────────────────────────────────────
    if task == "regression":
        metrics = regression_metrics(y_test, y_pred)
        m_cols  = st.columns(len(metrics))
        for i, (k, v) in enumerate(metrics.items()):
            color = "normal"
            if k == "R² Score":
                color = "normal" if v > 0.7 else "inverse"
            m_cols[i].metric(k, f"{v:.4f}")

        st.markdown('<div class="section-header">Actual vs Predicted</div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=y_test, y=y_pred, mode="markers",
                                 marker=dict(color="#1a73e8", opacity=0.6),
                                 name="Predictions"))
        mn, mx = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
        fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines",
                                 line=dict(color="red", dash="dash"), name="Perfect Fit"))
        fig.update_layout(xaxis_title="Actual", yaxis_title="Predicted",
                          title="Actual vs Predicted", height=400)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="section-header">Residuals Plot</div>', unsafe_allow_html=True)
        residuals = y_test - y_pred
        fig2 = make_subplots(rows=1, cols=2,
                             subplot_titles=["Residuals vs Predicted", "Residual Distribution"])
        fig2.add_trace(go.Scatter(x=y_pred, y=residuals, mode="markers",
                                  marker=dict(color="#34a853", opacity=0.6)), row=1, col=1)
        fig2.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=1)
        fig2.add_trace(go.Histogram(x=residuals, marker_color="#1a73e8",
                                    nbinsx=30, name="Residuals"), row=1, col=2)
        fig2.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig2, use_container_width=True)

        # Feature importance
        model = st.session_state.model
        if hasattr(model, "feature_importances_"):
            st.markdown('<div class="section-header">Feature Importances</div>', unsafe_allow_html=True)
            fi = pd.DataFrame({
                "Feature": st.session_state.feature_cols,
                "Importance": model.feature_importances_
            }).sort_values("Importance", ascending=True)
            fig3 = px.bar(fi, x="Importance", y="Feature", orientation="h",
                          title="Feature Importances", color="Importance",
                          color_continuous_scale="Blues")
            st.plotly_chart(fig3, use_container_width=True)

        st.markdown('<div class="section-header">Prediction vs Actual (Sample)</div>', unsafe_allow_html=True)
        sample_n = min(50, len(y_test))
        idx = np.arange(sample_n)
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(x=idx, y=y_test[:sample_n], mode="lines+markers",
                                  name="Actual", line=dict(color="#1a73e8")))
        fig4.add_trace(go.Scatter(x=idx, y=y_pred[:sample_n], mode="lines+markers",
                                  name="Predicted", line=dict(color="#ea4335")))
        fig4.update_layout(title=f"Actual vs Predicted (first {sample_n} samples)",
                           xaxis_title="Sample", yaxis_title="Value", height=350)
        st.plotly_chart(fig4, use_container_width=True)

    # ── Classification ─────────────────────────────────────────────────────
    else:
        metrics = classification_metrics(y_test, y_pred, y_prob)
        m_cols  = st.columns(len(metrics))
        for i, (k, v) in enumerate(metrics.items()):
            m_cols[i].metric(k, f"{v:.4f}")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<div class="section-header">Confusion Matrix</div>', unsafe_allow_html=True)
            cm = confusion_matrix(y_test, y_pred)
            fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                            title="Confusion Matrix",
                            labels=dict(x="Predicted", y="Actual"))
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown('<div class="section-header">Classification Report</div>', unsafe_allow_html=True)
            report = classification_report(y_test, y_pred, output_dict=True)
            report_df = pd.DataFrame(report).transpose().round(3)
            st.dataframe(report_df, use_container_width=True)

        if y_prob is not None and len(np.unique(y_test)) == 2:
            st.markdown('<div class="section-header">ROC Curve</div>', unsafe_allow_html=True)
            fpr, tpr, _ = roc_curve(y_test, y_prob[:, 1])
            auc_val      = roc_auc_score(y_test, y_prob[:, 1])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"ROC (AUC={auc_val:.3f})",
                                     line=dict(color="#1a73e8", width=2)))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random",
                                     line=dict(color="gray", dash="dash")))
            fig.update_layout(xaxis_title="FPR", yaxis_title="TPR",
                              title="ROC Curve", height=400)
            st.plotly_chart(fig, use_container_width=True)

        # Feature importance
        model = st.session_state.model
        if hasattr(model, "feature_importances_"):
            st.markdown('<div class="section-header">Feature Importances</div>', unsafe_allow_html=True)
            fi = pd.DataFrame({
                "Feature": st.session_state.feature_cols,
                "Importance": model.feature_importances_
            }).sort_values("Importance", ascending=True)
            fig3 = px.bar(fi, x="Importance", y="Feature", orientation="h",
                          title="Feature Importances", color="Importance",
                          color_continuous_scale="Greens")
            st.plotly_chart(fig3, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
#  PAGE: CHART SUGGESTIONS
# ═══════════════════════════════════════════════════════════════════════════

elif page == "💡 Chart Suggestions":
    st.markdown('<div class="main-header">💡 Smart Chart Suggestions</div>', unsafe_allow_html=True)
    st.caption("Based on your dataset structure, here are the most suitable charts:")

    suggestions = suggest_charts(df, numeric_cols, categorical_cols)
    if not suggestions:
        st.warning("Not enough column variety to suggest charts.")
    else:
        for chart_name, reason in suggestions:
            st.markdown(f"""
            <div class="suggest-box">
                <strong>{chart_name}</strong><br>{reason}
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">Dataset Summary for Chart Selection</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Numeric columns",     len(numeric_cols))
    c2.metric("Categorical columns", len(categorical_cols))
    c3.metric("Total rows",          f"{len(df):,}")

    if numeric_cols:
        st.markdown("**Numeric columns:** " + ", ".join(f"`{c}`" for c in numeric_cols))
    if categorical_cols:
        st.markdown("**Categorical columns:** " + ", ".join(f"`{c}`" for c in categorical_cols))

    st.markdown('<div class="section-header">Quick Auto-Plot</div>', unsafe_allow_html=True)
    st.caption("Click any button to instantly generate that chart for your dataset.")

    if numeric_cols:
        if st.button("📊 Auto Histogram (first numeric column)"):
            fig = px.histogram(df, x=numeric_cols[0], nbins=30, title=f"Histogram of {numeric_cols[0]}",
                               color_discrete_sequence=["#1a73e8"])
            st.plotly_chart(fig, use_container_width=True)

    if len(numeric_cols) >= 2:
        if st.button("🔵 Auto Scatter (first two numeric columns)"):
            fig = px.scatter(df, x=numeric_cols[0], y=numeric_cols[1],
                             title=f"{numeric_cols[0]} vs {numeric_cols[1]}",
                             trendline="ols", color_discrete_sequence=["#1a73e8"])
            st.plotly_chart(fig, use_container_width=True)

    if categorical_cols:
        if st.button("🥧 Auto Pie Chart (first categorical column)"):
            vc  = df[categorical_cols[0]].value_counts().head(10)
            fig = px.pie(values=vc.values, names=vc.index,
                         title=f"Distribution of {categorical_cols[0]}", hole=0.3)
            st.plotly_chart(fig, use_container_width=True)
            

    if len(numeric_cols) >= 2:
        if st.button("📈 Auto Correlation Heatmap"):
            corr = df[numeric_cols].corr()
            fig  = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                             title="Correlation Heatmap", color_continuous_midpoint=0)
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
