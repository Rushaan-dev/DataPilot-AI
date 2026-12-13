import io
import hashlib
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="DataPilot AI | AutoML Lab",
    page_icon="🧠",
    layout="wide",
)

# ============================================================
# UI THEME
# ============================================================

PALETTES = {
    "light": {"bg": "#f7f8fc", "surface": "#ffffff", "side": "#eef1f8", "text": "#141b2d",
              "muted": "#5f6b83", "border": "#e1e6f0", "primary": "#4f46e5", "soft": "#eef0ff"},
    "dark": {"bg": "#0d111c", "surface": "#161c2b", "side": "#121726", "text": "#e9edf7",
             "muted": "#9aa5bd", "border": "#2a3348", "primary": "#7c74ff", "soft": "#222545"},
}

CSS = """
.block-container { max-width: 1240px; padding-top: 3.5rem; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { border-right: 1px solid var(--border); }
.hero { padding: 2.1rem 2.3rem; border-radius: 22px; margin-bottom: 1.6rem;
  background: linear-gradient(120deg, #312e81, #4f46e5 55%, #0e7490);
  box-shadow: 0 14px 34px rgba(20,27,45,.18); }
.hero h1 { color: #fff !important; font-size: 2.2rem; margin: 0; padding: 0 0 .4rem; }
.hero p { color: #e6e9ff !important; margin: 0; max-width: 760px; }
.chip { display: inline-block; margin: 1rem .45rem 0 0; padding: .25rem .8rem; color: #fff;
  border-radius: 99px; font-size: .78rem; background: rgba(255,255,255,.16); }
.card-grid { display: grid; gap: 1rem; margin: .6rem 0 1.4rem;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 16px;
  padding: 1.2rem; transition: transform .15s, border-color .15s; }
.card:hover { transform: translateY(-3px); border-color: var(--primary); }
.card .icon { display: inline-block; font-size: 1.35rem; padding: .35rem .6rem;
  border-radius: 12px; background: var(--soft); }
.card h4 { margin: .7rem 0 .3rem; padding: 0; font-size: 1rem; color: var(--text); }
.card p { margin: 0; font-size: .87rem; color: var(--muted); }
.winner { padding: 1.2rem 1.4rem; border-radius: 16px; margin-bottom: 1rem;
  background: var(--soft); border: 1px solid var(--primary); color: var(--text);
  font-size: 1.4rem; font-weight: 800; }
div[data-testid="stMetric"] { background: var(--surface); border: 1px solid var(--border);
  border-left: 4px solid var(--primary); border-radius: 14px; padding: .9rem 1.1rem; }
[data-testid="stTabs"] [role="tablist"] { gap: .35rem; background: var(--surface);
  padding: .35rem; border: 1px solid var(--border); border-radius: 14px; }
[data-testid="stTabs"] [role="tab"] { border-radius: 10px; padding: .4rem 1.1rem; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { background: var(--primary); }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: #fff; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none; }
.stButton button, .stDownloadButton button { border-radius: 11px; min-height: 2.7rem; font-weight: 650; }
[data-testid="stExpander"] details { background: var(--surface);
  border: 1px solid var(--border); border-radius: 14px; }
"""


def save_theme():
    st.session_state["dp_dark"] = st.session_state["dp_toggle"]


def apply_theme():
    st.session_state.setdefault("dp_dark", False)
    st.session_state["dp_toggle"] = st.session_state["dp_dark"]
    st.sidebar.toggle("🌙 Dark mode", key="dp_toggle", on_change=save_theme)

    mode = "dark" if st.session_state["dp_dark"] else "light"
    colors = PALETTES[mode]
    options = {
        "theme.base": mode,
        "theme.primaryColor": colors["primary"],
        "theme.backgroundColor": colors["bg"],
        "theme.secondaryBackgroundColor": colors["side"],
        "theme.textColor": colors["text"],
    }
    if any(st._config.get_option(k) != v for k, v in options.items()):
        for key, value in options.items():
            st._config.set_option(key, value)
        st.rerun()

    variables = "".join(f"--{name}: {value};" for name, value in colors.items())
    st.markdown(f"<style>:root {{{variables}}}{CSS}</style>", unsafe_allow_html=True)


def show_hero(title, subtitle, chips):
    tags = "".join(f'<span class="chip">{chip}</span>' for chip in chips)
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p>{tags}</div>',
                unsafe_allow_html=True)


def show_cards(items):
    body = "".join(
        f'<div class="card"><span class="icon">{icon}</span><h4>{title}</h4><p>{text}</p></div>'
        for icon, title, text in items
    )
    st.markdown(f'<div class="card-grid">{body}</div>', unsafe_allow_html=True)


# ============================================================
# DEMO DATASET
# ============================================================

def create_demo_dataset(rows=1000, seed=42):
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 70, rows)
    tenure = rng.integers(1, 72, rows)
    monthly_charges = rng.uniform(20, 150, rows)
    support_calls = rng.integers(0, 10, rows)
    contract = rng.choice(["Monthly", "One Year", "Two Years"], rows)
    internet = rng.choice(["Fiber", "DSL", "No Internet"], rows)
    payment = rng.choice(["Credit Card", "Bank Transfer", "Electronic Check"], rows)

    logit = (
        -2.0
        + 0.035 * (monthly_charges - 70)
        - 0.045 * tenure
        + 0.35 * support_calls
        + np.where(contract == "Monthly", 1.1, -0.6)
    )
    probability = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, probability)

    return pd.DataFrame({
        "Age": age,
        "Tenure": tenure,
        "MonthlyCharges": monthly_charges.round(2),
        "SupportCalls": support_calls,
        "Contract": contract,
        "InternetService": internet,
        "PaymentMethod": payment,
        "Churn": churn,
    })


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset(uploaded_file):
    if uploaded_file.name.lower().endswith(".csv"):
        try:
            df = pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding="latin-1")
    else:
        df = pd.read_excel(uploaded_file)

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    df.columns = [
        str(c).strip() if str(c).strip() else f"Column_{i+1}"
        for i, c in enumerate(df.columns)
    ]

    if df.columns.duplicated().any():
        raise ValueError(
            "Your dataset contains duplicate column names. "
            "Please rename them before uploading."
        )
    return df


# ============================================================
# AUTOMATIC TASK DETECTION
# ============================================================

def detect_task(target):
    unique_count = target.nunique()
    if not pd.api.types.is_numeric_dtype(target) or unique_count <= 15:
        return "Classification"
    return "Regression"


# ============================================================
# DATA PREPROCESSING
# ============================================================

def create_preprocessor(X):
    numeric_columns = X.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = [c for c in X.columns if c not in numeric_columns]
    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=2,
                max_categories=50,
            )),
        ])
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    if not transformers:
        raise ValueError("No usable numerical or categorical features found.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


# ============================================================
# MODEL REGISTRY
# ============================================================

def get_models(task):
    if task == "Classification":
        return {
            "Logistic Regression (LR)": LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=42),
            "Support Vector Classifier (SVC)": SVC(
                kernel="rbf", class_weight="balanced"),
            "Random Forest (RF)": RandomForestClassifier(
                n_estimators=200, class_weight="balanced_subsample",
                random_state=42, n_jobs=-1),
            "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=5),
            "Artificial Neural Network (ANN)": MLPClassifier(
                hidden_layer_sizes=(100, 50), max_iter=600, random_state=42),
            "Extra Trees Classifier": ExtraTreesClassifier(
                n_estimators=200, class_weight="balanced",
                random_state=42, n_jobs=-1),
            "Decision Tree Classifier": DecisionTreeClassifier(
                class_weight="balanced", random_state=42),
        }

    return {
        "Linear Regression": LinearRegression(),
        "Support Vector Regression (SVR)": SVR(kernel="rbf", C=1.0, epsilon=0.1),
        "Random Forest Regressor (RF)": RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1),
        "K-Nearest Neighbors Regressor (KNN)": KNeighborsRegressor(n_neighbors=5),
        "Artificial Neural Network (ANN)": MLPRegressor(
            hidden_layer_sizes=(100, 50), max_iter=600, random_state=42),
        "Extra Trees Regressor": ExtraTreesRegressor(
            n_estimators=200, random_state=42, n_jobs=-1),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
    }


# ============================================================
# AUTO ML TRAINING ENGINE
# ============================================================

def run_automl(df, target, task, feature_columns, test_size, selected_models):
    data = df.copy()

    # Remove rows with missing target values.
    data = data.dropna(subset=[target])

    if task == "Regression":
        data[target] = pd.to_numeric(data[target], errors="coerce")
        data = data.dropna(subset=[target])

    X = data[feature_columns].copy()
    y = data[target].copy()

    # Remove features with no usable values or only one value.
    usable_columns = [
        c for c in X.columns
        if X[c].notna().any() and X[c].nunique(dropna=True) > 1
    ]
    X = X[usable_columns]

    if X.empty:
        raise ValueError("No useful features remain after preprocessing.")
    if len(X) < 30:
        raise ValueError("At least 30 usable rows are required for this experiment.")

    if task == "Classification":
        if y.nunique() < 2:
            raise ValueError("Classification requires at least two classes.")

        class_counts = y.value_counts()
        if class_counts.min() < 3:
            raise ValueError(
                "Each class needs at least 3 observations. "
                "Your dataset has classes with too few examples."
            )

        # Ensure the test set can contain at least one sample per class.
        actual_test_size = max(test_size, y.nunique() / len(y))
        if actual_test_size > 0.4:
            raise ValueError(
                "There are too many classes for the available rows. "
                "Please use a larger dataset."
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=actual_test_size, random_state=42, stratify=y)

        cv_folds = min(5, int(y_train.value_counts().min()))
        if cv_folds < 2:
            raise ValueError("Not enough training samples per class for cross-validation.")

        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scoring = "f1_weighted"

    else:
        if len(X) < 30:
            raise ValueError("Not enough observations for regression.")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42)
        cv = KFold(n_splits=min(5, len(X_train)), shuffle=True, random_state=42)
        scoring = "r2"

    all_models = get_models(task)
    models = {
        name: model
        for name, model in all_models.items()
        if name in selected_models
    }
    if not models:
        raise ValueError("Please select at least one model.")

    comparison = []
    trained_models = {}

    # Train and compare all candidate models.
    for model_name, model in models.items():
        try:
            pipeline = Pipeline([
                ("preprocessor", create_preprocessor(X_train)),
                ("model", model),
            ])

            # Cross-validation uses training data only.
            cv_scores = cross_val_score(
                pipeline, X_train, y_train,
                cv=cv, scoring=scoring, n_jobs=1, error_score="raise")

            # Fit the model on the complete training partition.
            pipeline.fit(X_train, y_train)

            # Evaluate on untouched test data.
            predictions = pipeline.predict(X_test)

            row = {
                "Model": model_name,
                "CV Score": round(float(cv_scores.mean()), 4),
                "CV Std": round(float(cv_scores.std()), 4),
            }

            if task == "Classification":
                row.update({
                    "Test Accuracy": round(accuracy_score(y_test, predictions), 4),
                    "Test Precision": round(precision_score(
                        y_test, predictions, average="weighted", zero_division=0), 4),
                    "Test Recall": round(recall_score(
                        y_test, predictions, average="weighted", zero_division=0), 4),
                    "Test F1": round(f1_score(
                        y_test, predictions, average="weighted", zero_division=0), 4),
                    "Balanced Accuracy": round(
                        balanced_accuracy_score(y_test, predictions), 4),
                })
            else:
                row.update({
                    "Test MAE": round(mean_absolute_error(y_test, predictions), 4),
                    "Test RMSE": round(float(np.sqrt(
                        mean_squared_error(y_test, predictions))), 4),
                    "Test R2": round(r2_score(y_test, predictions), 4),
                })

            comparison.append(row)
            trained_models[model_name] = {
                "pipeline": pipeline,
                "cv_score": float(cv_scores.mean()),
            }

        except Exception as error:
            st.warning(f"{model_name} could not be trained: {error}")

    if not trained_models:
        raise ValueError("All models failed. Check your target column and dataset.")

    # Select the winner using training cross-validation, not test scores.
    best_name = max(trained_models, key=lambda name: trained_models[name]["cv_score"])
    best_pipeline = trained_models[best_name]["pipeline"]
    best_predictions = best_pipeline.predict(X_test)

    comparison_df = pd.DataFrame(comparison).sort_values(
        "CV Score", ascending=False).reset_index(drop=True)

    # Calculate feature importance on held-out data.
    try:
        importance = permutation_importance(
            best_pipeline, X_test, y_test,
            n_repeats=5, random_state=42, scoring=scoring, n_jobs=1)
        importance_df = pd.DataFrame({
            "Feature": X_test.columns,
            "Importance": importance.importances_mean,
        }).sort_values("Importance", ascending=False).head(20)
    except Exception:
        importance_df = pd.DataFrame(columns=["Feature", "Importance"])

    predictions_df = pd.DataFrame({
        "Actual": np.asarray(y_test),
        "Predicted": np.asarray(best_predictions),
    })

    if task == "Classification":
        metrics = {
            "Accuracy": accuracy_score(y_test, best_predictions),
            "Precision": precision_score(
                y_test, best_predictions, average="weighted", zero_division=0),
            "Recall": recall_score(
                y_test, best_predictions, average="weighted", zero_division=0),
            "F1 Score": f1_score(
                y_test, best_predictions, average="weighted", zero_division=0),
            "Balanced Accuracy": balanced_accuracy_score(y_test, best_predictions),
        }
        labels = best_pipeline.named_steps["model"].classes_
        cm = confusion_matrix(y_test, best_predictions, labels=labels)
        confusion_df = pd.DataFrame(
            cm,
            index=[str(x) for x in labels],
            columns=[str(x) for x in labels],
        )
    else:
        metrics = {
            "MAE": mean_absolute_error(y_test, best_predictions),
            "RMSE": np.sqrt(mean_squared_error(y_test, best_predictions)),
            "R2 Score": r2_score(y_test, best_predictions),
        }
        confusion_df = None

    return {
        "best_name": best_name,
        "best_pipeline": best_pipeline,
        "comparison": comparison_df,
        "metrics": metrics,
        "importance": importance_df,
        "predictions": predictions_df,
        "confusion": confusion_df,
        "task": task,
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "feature_count": len(usable_columns),
        "target": target,
    }


# ============================================================
# APPLICATION INTERFACE
# ============================================================

with st.sidebar:
    st.title("🧠 DataPilot AI")
    st.caption("Machine learning workspace")

apply_theme()

with st.sidebar:
    st.divider()
    st.subheader("📁 Dataset")
    uploaded_file = st.file_uploader(
        "Upload CSV or Excel",
        type=["csv", "xlsx"],
        help="Your dataset is processed in this app session.",
    )
    if st.button("✨ Load demonstration dataset", use_container_width=True):
        st.session_state["automl_demo"] = create_demo_dataset()
        st.session_state.pop("automl_result", None)
        st.rerun()

show_hero(
    "AutoML Lab",
    "Train, compare and evaluate machine learning models without writing training code.",
    ["Classification", "Regression", "Explainability", "Model export"],
)

df = None

if uploaded_file is not None:
    try:
        df = load_dataset(uploaded_file)
        signature = (
            uploaded_file.name,
            hashlib.sha256(uploaded_file.getvalue()).hexdigest(),
        )
        if st.session_state.get("automl_signature") != signature:
            st.session_state.pop("automl_result", None)
            st.session_state["automl_signature"] = signature
    except Exception as error:
        st.error(f"Dataset loading error: {error}")
elif "automl_demo" in st.session_state:
    df = st.session_state["automl_demo"]

if df is None:
    st.subheader("Start with a dataset")
    st.write("Upload a CSV or Excel file from the sidebar, or load the demonstration dataset.")
    show_cards([
        ("🎯", "1. Prepare", "Pick a target, input features and the test split."),
        ("⚙️", "2. Train", "Compare up to 7 algorithms using cross-validation."),
        ("🔍", "3. Understand", "Review metrics, feature importance and predictions."),
        ("💾", "4. Export", "Download the model, predictions and comparison."),
    ])
    st.stop()

# ------------------------------------------------------------
# DATASET OVERVIEW
# ------------------------------------------------------------

st.subheader("📁 Dataset overview")
dataset_name = uploaded_file.name if uploaded_file is not None else "Built-in demonstration dataset"
st.caption(f"Current dataset: **{dataset_name}**")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", f"{len(df.columns):,}")
c3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
c4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

with st.expander("Preview dataset"):
    st.dataframe(df.head(100), use_container_width=True, hide_index=True)

# ------------------------------------------------------------
# EXPERIMENT CONFIGURATION
# ------------------------------------------------------------

st.subheader("🎯 Configure your experiment")

with st.container(border=True):
    target_col, task_col = st.columns(2)
    with target_col:
        target = st.selectbox(
            "Target variable",
            options=df.columns,
            index=len(df.columns) - 1,
            help="The column your model will learn to predict.",
        )
    with task_col:
        detected_task = detect_task(df[target])
        task_option = st.selectbox(
            "Learning task", ["Auto detect", "Classification", "Regression"])
        task = detected_task if task_option == "Auto detect" else task_option

    st.info(f"Experiment type: **{task}**")

    available_models = get_models(task)
    if task == "Classification":
        default_models = [
            "Logistic Regression (LR)",
            "Random Forest (RF)",
            "Support Vector Classifier (SVC)",
        ]
    else:
        default_models = [
            "Linear Regression",
            "Random Forest Regressor (RF)",
            "Support Vector Regression (SVR)",
        ]

    model_widget_key = f"automl_models_{task.lower()}"
    if model_widget_key not in st.session_state:
        st.session_state[model_widget_key] = default_models

    selected_models = st.multiselect(
        "Algorithms to train",
        options=list(available_models.keys()),
        key=model_widget_key,
    )
    st.caption(f"{len(selected_models)} of {len(available_models)} algorithms selected.")

    feature_options = [c for c in df.columns if c != target]
    selected_features = st.multiselect(
        "Input features",
        options=feature_options,
        default=feature_options,
        help="Remove identifiers or columns that should not be used for prediction.",
    )

    setting_col1, setting_col2 = st.columns(2)
    with setting_col1:
        test_size = st.slider(
            "Test data percentage", min_value=15, max_value=40, value=20, step=5) / 100
    with setting_col2:
        remove_duplicates = st.checkbox("Remove duplicate rows before training", value=False)

    st.caption(
        "Preprocessing is fitted inside each cross-validation fold. "
        "The test set is not used to select the winning model."
    )
    run_clicked = st.button(
        "🚀 Run AutoML experiment", type="primary", use_container_width=True)

if run_clicked:
    try:
        if not selected_features:
            raise ValueError("Select at least one input feature.")
        if not selected_models:
            raise ValueError("Select at least one machine-learning model.")

        training_df = df.copy()
        if remove_duplicates:
            training_df = training_df.drop_duplicates()

        with st.spinner("Training models and comparing results..."):
            result = run_automl(
                training_df, target, task,
                selected_features, test_size, selected_models)
            st.session_state["automl_result"] = result

        st.success("Experiment completed successfully.")
    except Exception as error:
        st.error(f"Experiment failed: {error}")

# ------------------------------------------------------------
# RESULTS DASHBOARD
# ------------------------------------------------------------

result = st.session_state.get("automl_result")

if result is None:
    st.info("Configure your experiment and click **Run AutoML experiment** to see results.")
    st.stop()

st.divider()
st.subheader("🏆 Experiment results")
st.markdown(f'<div class="winner">Best model: {result["best_name"]}</div>',
            unsafe_allow_html=True)

train_col, test_col, feature_col = st.columns(3)
train_col.metric("Training rows", f"{result['training_rows']:,}")
test_col.metric("Test rows", f"{result['testing_rows']:,}")
feature_col.metric("Input features", result["feature_count"])

st.caption(
    "The winner is selected by cross-validation on training data. "
    "Metrics below come from the separate test set."
)

performance_tab, explain_tab, predictions_tab = st.tabs(
    ["📈 Performance", "🔍 Explainability", "📋 Predictions & export"])

with performance_tab:
    metric_columns = st.columns(len(result["metrics"]))
    for index, (name, value) in enumerate(result["metrics"].items()):
        metric_columns[index].metric(name, f"{value:.4f}")

    st.markdown("#### Model comparison")
    st.dataframe(result["comparison"], use_container_width=True, hide_index=True)

    comparison_chart = px.bar(
        result["comparison"], x="Model", y="CV Score", color="Model",
        title="Cross-validation score", text_auto=".3f")
    comparison_chart.update_layout(showlegend=False)
    st.plotly_chart(comparison_chart, use_container_width=True)

    if result["task"] == "Classification":
        confusion_fig = px.imshow(
            result["confusion"], text_auto=True, aspect="auto",
            color_continuous_scale="Blues", title="Confusion matrix",
            labels={"x": "Predicted", "y": "Actual", "color": "Count"})
        st.plotly_chart(confusion_fig, use_container_width=True)
    else:
        predictions = result["predictions"]
        regression_fig = px.scatter(
            predictions, x="Actual", y="Predicted",
            title="Actual vs predicted", opacity=0.7)
        low = min(predictions["Actual"].min(), predictions["Predicted"].min())
        high = max(predictions["Actual"].max(), predictions["Predicted"].max())
        regression_fig.add_shape(
            type="line", x0=low, y0=low, x1=high, y1=high, line=dict(dash="dash"))
        st.plotly_chart(regression_fig, use_container_width=True)

with explain_tab:
    st.write(
        "Permutation importance measures how much performance changes when a feature "
        "is shuffled. It shows predictive contribution, not causation."
    )
    importance = result["importance"]
    if not importance.empty:
        importance_fig = px.bar(
            importance, x="Importance", y="Feature", orientation="h",
            title="Top important features", color="Importance",
            color_continuous_scale="Blues")
        importance_fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(importance_fig, use_container_width=True)
        st.dataframe(importance, use_container_width=True, hide_index=True)
    else:
        st.info("Feature importance could not be calculated.")

with predictions_tab:
    st.dataframe(result["predictions"].head(100), use_container_width=True, hide_index=True)

    model_buffer = io.BytesIO()
    joblib.dump(result["best_pipeline"], model_buffer)

    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "⬇️ Predictions CSV",
        data=result["predictions"].to_csv(index=False).encode("utf-8"),
        file_name="automl_predictions.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "⬇️ Best model (.joblib)",
        data=model_buffer.getvalue(),
        file_name="best_automl_model.joblib",
        mime="application/octet-stream",
        use_container_width=True,
    )
    d3.download_button(
        "⬇️ Model comparison CSV",
        data=result["comparison"].to_csv(index=False).encode("utf-8"),
        file_name="automl_model_comparison.csv",
        mime="text/csv",
        use_container_width=True,
    )

st.caption(
    "Educational AutoML prototype. Results depend on data quality, sample size and "
    "class balance, and do not guarantee production performance."
)