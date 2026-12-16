import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION & STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="StarCraft II Skill Tier Prediction | Data Mining Portfolio",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for clean cards & metrics
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 16px;
        border-left: 5px solid #1f77b4;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 45px;
        white-space: pre-wrap;
        border-radius: 6px 6px 0px 0px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

sns.set_theme(style="whitegrid", palette="muted")

# -----------------------------------------------------------------------------
# CONSTANTS & EXACT NOTEBOOK RESULTS (FALLBACK + VERIFICATION)
# -----------------------------------------------------------------------------
RANDOM_STATE = 42
FEATURE_NAMES = [
    "APM",
    "SelectByHotkeys",
    "AssignToHotkeys",
    "UniqueHotkeys",
    "MinimapAttacks",
    "MinimapRightClicks",
    "NumberOfPACs",
    "GapBetweenPACs",
    "ActionLatency",
    "ActionsInPAC",
    "TotalMapExplored",
    "WorkersMade",
    "UniqueUnitsMade",
    "ComplexUnitsMade",
    "ComplexAbilitiesUsed",
]
COLS_EXCLUDED = ["LeagueIndex", "GameID", "Age", "HoursPerWeek", "TotalHours"]

# Exact descriptive statistics from the executed notebook
NOTEBOOK_STATS = pd.DataFrame(
    {
        "Feature": FEATURE_NAMES,
        "Mean": [117.0469, 0.0043, 0.0004, 4.3647, 0.0001, 0.0004, 0.0035, 40.3616, 63.7394, 5.2730, 22.1317, 0.0010, 6.5340, 0.0001, 0.0001],
        "Median (50%)": [108.0102, 0.0025, 0.0004, 4.0000, 0.0000, 0.0003, 0.0034, 36.7235, 60.9318, 5.0955, 22.0000, 0.0009, 6.0000, 0.0000, 0.0000],
        "Std Dev": [51.9453, 0.0053, 0.0002, 2.3603, 0.0002, 0.0004, 0.0010, 17.1536, 19.2389, 1.4948, 7.4317, 0.0005, 1.8577, 0.0001, 0.0003],
        "Min": [22.0596, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0007, 6.6667, 24.0936, 2.0389, 5.0000, 0.0001, 2.0000, 0.0000, 0.0000],
        "Max": [389.8314, 0.0431, 0.0018, 10.0000, 0.0030, 0.0040, 0.0080, 237.1429, 176.3721, 18.5581, 58.0000, 0.0051, 13.0000, 0.0009, 0.0031],
    }
)

# -----------------------------------------------------------------------------
# DATA LOADING & LIVE PIPELINE EXECUTION (IF skillcraft.csv IS PRESENT)
# -----------------------------------------------------------------------------
@st.cache_data
def load_and_run_pipeline(uploaded_file=None):
    """Loads skillcraft.csv if available (local or uploaded) and runs the exact notebook pipeline."""
    df = None
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file, na_values=["?"])
    elif Path("skillcraft.csv").exists():
        df = pd.read_csv("skillcraft.csv", na_values=["?"])

    if df is None:
        return None

    y_raw = (df["LeagueIndex"] >= 5).astype(int)
    X_raw = df.drop(columns=COLS_EXCLUDED).copy()

    # Deduplication before split (identical to notebook)
    keep_mask = ~X_raw.duplicated(keep="first")
    X_clean = X_raw.loc[keep_mask].copy()
    y_clean = y_raw.loc[keep_mask].copy()

    # 60 / 20 / 20 Stratified Split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_clean, y_clean, test_size=0.40, random_state=RANDOM_STATE, stratify=y_clean
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp
    )

    preprocessor = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_train_prep = preprocessor.fit_transform(X_train)
    X_val_prep = preprocessor.transform(X_val)
    X_test_prep = preprocessor.transform(X_test)

    models = {
        "Baseline (Prior)": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree (max_depth=5)": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
    }

    val_probas = {}
    test_probas = {}
    for name, clf in models.items():
        clf.fit(X_train_prep, y_train)
        val_probas[name] = clf.predict_proba(X_val_prep)[:, 1]
        test_probas[name] = clf.predict_proba(X_test_prep)[:, 1]

    # Optimal threshold search on Validation (Max F1)
    prec_val, rec_val, thresholds_val = precision_recall_curve(
        y_val, val_probas["Logistic Regression"]
    )
    denom = prec_val[:-1] + rec_val[:-1]
    f1_val_curve = np.where(denom > 0, 2 * (prec_val[:-1] * rec_val[:-1]) / denom, 0.0)
    best_idx = int(np.argmax(f1_val_curve))
    best_threshold = float(thresholds_val[best_idx])

    return {
        "df": df,
        "X_clean": X_clean,
        "y_clean": y_clean,
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "models": models,
        "val_probas": val_probas,
        "test_probas": test_probas,
        "best_threshold": best_threshold,
        "prec_val": prec_val,
        "rec_val": rec_val,
        "thresholds_val": thresholds_val,
        "f1_val_curve": f1_val_curve,
    }


# -----------------------------------------------------------------------------
# SIDEBAR NAVIGATION & DATASET UPLOAD
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("🎮 StarCraft II ML")
    st.caption("Data Mining Final Project — Mattéo Dabout")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "1. Project Overview & Business Framing",
            "2. Exploratory Data Analysis (EDA)",
            "3. Data Preparation & Leakage Control",
            "4. Model Comparison & Test Evaluation",
            "5. Interactive Simulator & Threshold Tuning",
        ],
    )

    st.markdown("---")
    st.subheader("📂 Dataset Connection")
    uploaded_csv = st.file_uploader(
        "Optional: Upload skillcraft.csv for live plots & inference",
        type=["csv"],
        help="If skillcraft.csv is in the app folder or uploaded here, live interactive charts and predictions are enabled. Otherwise, exact pre-computed notebook results are displayed.",
    )

    pipeline_data = load_and_run_pipeline(uploaded_csv)
    if pipeline_data is not None:
        st.success("✅ Live dataset loaded (`skillcraft.csv`)")
    else:
        st.info("ℹ️ Running in Standalone Report Mode (pre-computed notebook results). Upload `skillcraft.csv` to unlock live simulator.")

    st.markdown("---")
    st.markdown(
        "**Tech Stack:** Python 3.14 · Scikit-Learn · Pandas · Seaborn · Streamlit"
    )

# -----------------------------------------------------------------------------
# HEADER BANNER
# -----------------------------------------------------------------------------
st.title("🏆 StarCraft II High-Tier Competitive Player Detection")
st.markdown(
    "Predicting **Diamond+ League Tier (`LeagueIndex >= 5`)** exclusively from **in-game behavioral telemetry** (APM, hotkey usage, minimap awareness, and Perception-Action Cycles)."
)
st.markdown("---")

# =============================================================================
# SECTION 1: PROJECT OVERVIEW & BUSINESS FRAMING
# =============================================================================
if page == "1. Project Overview & Business Framing":
    st.header("1. Business Framing & Problem Definition")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", "3,395", "3,394 after dedup")
    col2.metric("In-Game Features", "15", "5 metadata cols dropped")
    col3.metric("Target Class (Diamond+)", "44.68%", "1,517 positive records")
    col4.metric("Best Test AP Score", "0.8502", "+0.4040 vs Baseline")

    st.markdown("### 🎯 Core Objectives & Real-World Use Cases")
    c1, c2 = st.columns(2)
    with c1:
        st.info(
            """
            **Unit of Analysis & Target Variable**
            * **Observation Unit:** One recorded game / player telemetry profile (`GameID`) in StarCraft II.
            * **Binary Target (`y`):** `1` if the player belongs to **Diamond league or higher (`LeagueIndex >= 5`)**, `0` otherwise.
            * **Strict Feature Constraint:** Predictions rely **solely on in-game actions** (speed, hotkeys, map control, latency) — excluding self-reported demographics (`Age`, `HoursPerWeek`, `TotalHours`).
            """
        )
    with c2:
        st.success(
            """
            **Deployment Timing & Operational Value**
            * **When is it used?** Immediately after a match or short placement series.
            * **Automated Matchmaking Calibration:** Rapidly places newly created accounts into their true skill bracket without dozens of calibration games.
            * **Smurf Detection System:** Flags high-skill Diamond+ players (`y = 1`) intentionally playing on low-ranked accounts (`LeagueIndex < 5`).
            """
        )

    st.markdown("### ⚖️ Operational Cost of Classification Errors")
    err_col1, err_col2 = st.columns(2)
    with err_col1:
        st.warning(
            """
            **False Positive (FP): `y = 0` predicted as `ŷ = 1`**
            * **Scenario:** A sub-Diamond player is mistakenly classified as Diamond+.
            * **Consequence:** Placed against vastly superior opponents (leading to frustrating, one-sided losses and churn) or falsely flagged by anti-smurf moderation.
            """
        )
    with err_col2:
        st.error(
            """
            **False Negative (FN): `y = 1` predicted as `ŷ = 0`**
            * **Scenario:** A true Diamond+ player is classified as sub-Diamond.
            * **Consequence:** Remains in lower leagues where they unfairly dominate casual players, degrading ladder integrity and matchmaking balance.
            """
        )

    st.markdown("### 🗺️ End-to-End Methodology Pipeline")
    st.markdown(
        """
        1. **Data Audit & EDA:** Inspected 3,395 rows × 20 columns, identified 168 missing values (`?` → `NaN`) isolated in excluded demographic columns, and analyzed right-skewed behavioral distributions.
        2. **Leakage-Free Preparation:** Dropped non-behavioral columns, removed 1 exact predictor duplicate (`GameID 4064` & `4075`) prior to splitting, and performed a **60% / 20% / 20% stratified split** (`RANDOM_STATE = 42`).
        3. **Preprocessing Pipeline:** Fitted `SimpleImputer(strategy="median")` + `StandardScaler()` exclusively on the training set (`2,036` rows).
        4. **Model Selection & Threshold Optimization:** Benchmarked `DummyClassifier`, `LogisticRegression`, and `DecisionTreeClassifier(max_depth=5)` on Validation using **Average Precision (AP)**, tuned the **F1-optimal probability threshold (`0.4085`)**, and evaluated once on the frozen Test set (`679` rows).
        """
    )

# =============================================================================
# SECTION 2: EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================
elif page == "2. Exploratory Data Analysis (EDA)":
    st.header("2. Dataset Audit & Exploratory Data Analysis")

    tab1, tab2, tab3 = st.tabs(
        ["📊 Summary Statistics & Audit", "📈 Distributions & Class Separation", "💡 Key Takeaways for Modeling"]
    )

    with tab1:
        st.subheader("Dataset Structure & Missing Value Audit")
        audit_c1, audit_c2 = st.columns([1.2, 1])
        with audit_c1:
            st.markdown(
                """
                * **Raw Dimensions:** `3,395` rows × `20` columns (`15 float64`, `5 int64` after parsing `?` as `NaN`).
                * **Class Balance:** Moderately balanced binary target:
                  * **Class `0` (< Diamond):** `1,878` records (`55.32%`)
                  * **Class `1` (Diamond+):** `1,517` records (`44.68%`)
                * **Exact Row Duplicates:** `0` across all 20 columns; `1` duplicate across the 15 action predictors.
                """
            )
        with audit_c2:
            na_df = pd.DataFrame(
                {
                    "Column (Excluded)": ["Age", "HoursPerWeek", "TotalHours"],
                    "Missing Values": [55, 56, 57],
                    "Missing (%)": ["1.62%", "1.65%", "1.68%"],
                }
            )
            st.markdown("**Missing Values Breakdown (Total: 168 `NaN`s):**")
            st.dataframe(na_df, use_container_width=True, hide_index=True)
            st.caption("Zero missing values exist across the 15 retained in-game behavioral features.")

        st.subheader("Descriptive Statistics of the 15 Behavioral Predictors")
        st.dataframe(
            NOTEBOOK_STATS.style.format(
                {
                    "Mean": "{:.4f}",
                    "Median (50%)": "{:.4f}",
                    "Std Dev": "{:.4f}",
                    "Min": "{:.4f}",
                    "Max": "{:.4f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with tab2:
        if pipeline_data is not None:
            df = pipeline_data["df"]
            target_preview = (df["LeagueIndex"] >= 5).astype(int)

            st.subheader("Interactive Feature Distribution Explorer")
            selected_feat = st.selectbox(
                "Select an in-game predictor to inspect:",
                FEATURE_NAMES,
                index=0,
            )

            fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

            # 1. Target distribution
            counts = target_preview.value_counts().sort_index()
            sns.barplot(
                x=["0 (< Diamond)", "1 (Diamond+)"],
                y=counts.values,
                ax=axes[0],
                hue=["0 (< Diamond)", "1 (Diamond+)"],
                legend=False,
            )
            axes[0].set_title("Target Distribution (LeagueIndex >= 5)")
            axes[0].set_ylabel("Number of Records")
            for i, v in enumerate(counts.values):
                axes[0].text(i, v + 30, f"{v} ({v/len(df)*100:.1f}%)", ha="center", fontweight="bold")

            # 2. Histogram of selected feature
            sns.histplot(df[selected_feat], bins=40, kde=True, ax=axes[1], color="steelblue")
            axes[1].axvline(
                df[selected_feat].mean(),
                color="red",
                linestyle="--",
                label=f"Mean: {df[selected_feat].mean():.4f}",
            )
            axes[1].axvline(
                df[selected_feat].median(),
                color="green",
                linestyle="-",
                label=f"Median: {df[selected_feat].median():.4f}",
            )
            axes[1].set_title(f"{selected_feat} Distribution")
            axes[1].set_xlabel(selected_feat)
            axes[1].legend()

            # 3. Boxplot by class
            sns.boxplot(x=target_preview, y=df[selected_feat], ax=axes[2])
            axes[2].set_title(f"{selected_feat} by Skill Tier")
            axes[2].set_xlabel("Class (0 = < Diamond, 1 = Diamond+)")
            axes[2].set_ylabel(selected_feat)

            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.warning(
                "Upload `skillcraft.csv` in the sidebar to generate interactive feature histograms and class-conditional boxplots."
            )
            st.markdown(
                """
                **Key APM Findings from Notebook EDA:**
                * **Overall APM:** Mean = `117.05`, Median = `108.01`, Std = `51.95`, Range = `[22.06, 389.83]`.
                * **Right-Skewness:** Professional and semi-pro players create a long right tail in `APM`, `SelectByHotkeys`, and `MinimapAttacks`.
                * **Class Separation:** Diamond+ players exhibit markedly higher `APM`, `NumberOfPACs`, and hotkey utilization, alongside lower `ActionLatency` and `GapBetweenPACs`.
                """
            )

    with tab3:
        st.subheader("How EDA Findings Shaped Our Modeling Pipeline")
        st.markdown(
            """
            1. **Extreme Scale Heterogeneity (`10⁻⁴` vs `10²`):**
               * `APM` spans `22` to `390`, whereas rate-based action features (`AssignToHotkeys`, `MinimapAttacks`, `ComplexUnitsMade`) lie around `0.0001` to `0.004`.
               * **Impact:** Standardization (`StandardScaler`) is mandatory so `APM` does not dominate L2 regularization in Logistic Regression or Euclidean distances in clustering.
            2. **Legitimate Right-Tail Outliers:**
               * High values in `APM` or `MinimapAttacks` represent genuine mechanical mastery rather than sensor errors.
               * **Impact:** Outliers were **preserved** rather than clipped or discarded.
            3. **Clean Behavioral Feature Space:**
               * All `168` missing values belong to excluded variables (`Age`, `HoursPerWeek`, `TotalHours`). We still include `SimpleImputer(strategy="median")` in the pipeline for production resilience.
            """
        )

# =============================================================================
# SECTION 3: DATA PREPARATION & LEAKAGE CONTROL
# =============================================================================
elif page == "3. Data Preparation & Leakage Control":
    st.header("3. Data Preparation & Anti-Leakage Architecture")

    st.subheader("3.1 Feature Selection & Deduplication Audit")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Excluded Columns (5):**")
        excl_df = pd.DataFrame(
            {
                "Column": COLS_EXCLUDED,
                "Reason for Exclusion": [
                    "Used to construct binary target (LeagueIndex >= 5)",
                    "Technical match identifier with no predictive meaning",
                    "Demographic metadata (non-gameplay)",
                    "Self-reported weekly playtime (non-gameplay)",
                    "Self-reported cumulative playtime (non-gameplay)",
                ],
            }
        )
        st.dataframe(excl_df, use_container_width=True, hide_index=True)

    with c2:
        st.markdown("**Pre-Split Duplicate Inspection:**")
        dup_df = pd.DataFrame(
            {
                "Row Index": [1401, 1409],
                "GameID": [4064, 4075],
                "LeagueIndex": [5, 5],
                "APM": [95.5704, 95.5704],
                "ActionLatency": [63.3088, 63.3088],
                "Target (y)": [1, 1],
            }
        )
        st.dataframe(dup_df, use_container_width=True, hide_index=True)
        st.caption(
            "One exact duplicate pair on all 15 features was detected with identical target (`y=1`). Keeping the first occurrence (`3,394` rows) prevents train/test leakage. Contradictory label groups: `0`."
        )

    st.subheader("3.2 Stratified 60% / 20% / 20% Dataset Split")
    split_df = pd.DataFrame(
        {
            "Split": ["Training Set (Train)", "Validation Set (Val)", "Test Set (Frozen)", "Total Deduplicated"],
            "Sample Count": [2036, 679, 679, 3394],
            "Share of Total (%)": [59.99, 20.01, 20.01, 100.00],
            "Positive Class (y = 1)": [909, 304, 303, 1516],
            "Positive Rate (%)": [44.65, 44.77, 44.62, 44.67],
        }
    )
    st.dataframe(
        split_df.style.format({"Share of Total (%)": "{:.2f}%", "Positive Rate (%)": "{:.2f}%"}),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("3.3 Leakage-Free Scikit-Learn Preprocessing Pipeline")
    st.code(
        """
preprocessor = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# Fitted strictly on X_train (2,036 rows)
X_train_prep = preprocessor.fit_transform(X_train)
X_val_prep   = preprocessor.transform(X_val)
X_test_prep  = preprocessor.transform(X_test)
        """,
        language="python",
    )

# =============================================================================
# SECTION 4: MODEL COMPARISON & TEST EVALUATION
# =============================================================================
elif page == "4. Model Comparison & Test Evaluation":
    st.header("4. Classifier Benchmarking, Threshold Tuning & Final Test Evaluation")

    st.subheader("4.1 Validation Set Model Selection (Metric: Average Precision)")
    val_col1, val_col2 = st.columns([1.1, 1])
    with val_col1:
        val_comp_df = pd.DataFrame(
            {
                "Model": [
                    "Logistic Regression (L2, max_iter=1000)",
                    "Decision Tree Classifier (max_depth=5)",
                    "Dummy Baseline (strategy='prior')",
                ],
                "Validation AP": [0.8739, 0.7840, 0.4477],
                "Gain vs Baseline": ["+0.4262", "+0.3363", "0.0000"],
                "Status": ["Selected 🏆", "Runner-up", "Reference"],
            }
        )
        st.dataframe(
            val_comp_df.style.format({"Validation AP": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown(
            """
            * **Winner:** **Logistic Regression** outperforms the depth-5 Decision Tree by **+0.0899 AP** on Validation (`0.8739` vs `0.7840`), indicating that skill tier boundaries combine smoothly across standardized continuous telemetry features.
            * **Threshold Optimization (Validation):** Maximizing the F1-score along the Validation Precision-Recall curve yields an optimal threshold of **`0.4085`** (Validation Precision = `0.7623`, Recall = `0.8651`, F1 = `0.8105`).
            """
        )

    with val_col2:
        fig_val, ax_val = plt.subplots(figsize=(7, 4))
        model_names = ["Logistic\nRegression", "Decision Tree\n(depth=5)", "Dummy\nBaseline"]
        ap_scores = [0.8739, 0.7840, 0.4477]
        colors = ["#1f77b4", "#ff7f0e", "#7f7f7f"]
        bars = ax_val.bar(model_names, ap_scores, color=colors, width=0.55)
        ax_val.set_ylim(0, 1.0)
        ax_val.set_ylabel("Average Precision (AP)")
        ax_val.set_title("Validation Average Precision Comparison")
        for bar, score in zip(bars, ap_scores):
            ax_val.text(
                bar.get_x() + bar.get_width() / 2,
                score + 0.02,
                f"{score:.4f}",
                ha="center",
                fontweight="bold",
            )
        plt.tight_layout()
        st.pyplot(fig_val)

    st.markdown("---")
    st.subheader("4.2 Single Final Evaluation on Frozen Test Set (n = 679)")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Average Precision", "0.8502", "Baseline: 0.4462")
    m2.metric("Test F1-Score (τ = 0.4085)", "0.7704", "+0.0196 vs default 0.50")
    m3.metric("Test Recall (τ = 0.4085)", "80.86%", "+6.27% vs default 0.50")
    m4.metric("Test Precision (τ = 0.4085)", "73.57%", "-2.02% vs default 0.50")

    test_table = pd.DataFrame(
        {
            "Decision Threshold": ["Default Threshold (0.5000)", "Optimal Val Threshold (0.4085)"],
            "TN": [303, 288],
            "FP": [73, 88],
            "FN": [77, 58],
            "TP": [226, 245],
            "Precision": [0.7559, 0.7357],
            "Recall": [0.7459, 0.8086],
            "F1-Score": [0.7508, 0.7704],
        }
    )
    st.dataframe(
        test_table.style.format({"Precision": "{:.4f}", "Recall": "{:.4f}", "F1-Score": "{:.4f}"}),
        use_container_width=True,
        hide_index=True,
    )

    # Confusion matrices & PR Curve
    cm_col1, cm_col2, pr_col = st.columns([1, 1, 1.3])

    with cm_col1:
        fig_cm1, ax_cm1 = plt.subplots(figsize=(4.5, 4))
        cm_default = np.array([[303, 73], [77, 226]])
        sns.heatmap(
            cm_default,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax_cm1,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"],
        )
        ax_cm1.set_title("Test Confusion Matrix (τ = 0.50)")
        plt.tight_layout()
        st.pyplot(fig_cm1)

    with cm_col2:
        fig_cm2, ax_cm2 = plt.subplots(figsize=(4.5, 4))
        cm_opt = np.array([[288, 88], [58, 245]])
        sns.heatmap(
            cm_opt,
            annot=True,
            fmt="d",
            cmap="Greens",
            cbar=False,
            ax=ax_cm2,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"],
        )
        ax_cm2.set_title("Test Confusion Matrix (τ = 0.4085)")
        plt.tight_layout()
        st.pyplot(fig_cm2)

    with pr_col:
        if pipeline_data is not None:
            fig_pr, ax_pr = plt.subplots(figsize=(5.5, 4))
            y_test = pipeline_data["y_test"]
            for name, probs in pipeline_data["test_probas"].items():
                p, r, _ = precision_recall_curve(y_test, probs)
                ap = average_precision_score(y_test, probs)
                ax_pr.plot(r, p, label=f"{name} (AP={ap:.4f})", lw=2)
            ax_pr.scatter([0.8086], [0.7357], color="red", zorder=5, s=70, label="Chosen τ=0.4085")
            ax_pr.set_xlabel("Recall")
            ax_pr.set_ylabel("Precision")
            ax_pr.set_title("Test Precision-Recall Curves")
            ax_pr.legend(loc="lower left", fontsize=8)
            plt.tight_layout()
            st.pyplot(fig_pr)
        else:
            st.info(
                """
                **Threshold Trade-off Analysis:**
                * Lowering the decision boundary from `0.5000` to `0.4085` captures **19 additional true Diamond+ players** (`TP`: `226 → 245`, cutting `FN` from `77` to `58`).
                * For **smurf detection & placement calibration**, higher recall (`80.86%`) ensures fewer high-skill players slip into low-elo lobbies while improving overall F1 (`0.7508 → 0.7704`).
                """
            )

    if pipeline_data is not None:
        st.markdown("---")
        st.subheader("4.3 Logistic Regression Feature Weights (Standardized Coefficients)")
        logreg = pipeline_data["models"]["Logistic Regression"]
        coef_df = pd.DataFrame(
            {"Feature": FEATURE_NAMES, "Coefficient": logreg.coef_[0]}
        ).sort_values("Coefficient", ascending=True)

        fig_coef, ax_coef = plt.subplots(figsize=(10, 5))
        colors_coef = ["#d62728" if c < 0 else "#2ca02c" for c in coef_df["Coefficient"]]
        ax_coef.barh(coef_df["Feature"], coef_df["Coefficient"], color=colors_coef)
        ax_coef.axvline(0, color="black", linewidth=0.8)
        ax_coef.set_title("Standardized Logistic Regression Weights (+ pushes toward Diamond+, - toward < Diamond)")
        ax_coef.set_xlabel("Log-Odds Weight (Standardized Feature Scale)")
        plt.tight_layout()
        st.pyplot(fig_coef)

# =============================================================================
# SECTION 5: INTERACTIVE SIMULATOR & THRESHOLD TUNING
# =============================================================================
elif page == "5. Interactive Simulator & Threshold Tuning":
    st.header("5. Interactive Matchmaking & Smurf Detection Simulator")

    if pipeline_data is None:
        st.warning(
            "⚠️ Live inference requires `skillcraft.csv`. Please upload `skillcraft.csv` using the sidebar uploader to test custom player profiles and interactively slide the decision threshold."
        )
    else:
        st.markdown(
            "Adjust in-game behavioral metrics below to simulate how the **Logistic Regression** model classifies a player's skill tier in real time."
        )

        threshold_slider = st.slider(
            "Decision Threshold (τ)",
            min_value=0.05,
            max_value=0.95,
            value=round(pipeline_data["best_threshold"], 4),
            step=0.01,
            help="Default is 0.4085 (optimal F1 threshold tuned on Validation).",
        )

        # Live test metrics at chosen threshold
        y_test = pipeline_data["y_test"]
        test_probs = pipeline_data["test_probas"]["Logistic Regression"]
        y_pred_custom = (test_probs >= threshold_slider).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_custom).ravel()

        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Test Precision", f"{precision_score(y_test, y_pred_custom, zero_division=0):.4f}")
        sc2.metric("Test Recall", f"{recall_score(y_test, y_pred_custom, zero_division=0):.4f}")
        sc3.metric("Test F1-Score", f"{f1_score(y_test, y_pred_custom, zero_division=0):.4f}")
        sc4.metric("Test Confusion (TN/FP/FN/TP)", f"{tn}/{fp}/{fn}/{tp}")

        st.markdown("---")
        st.subheader("🎮 Custom Player Telemetry Input")

        preset = st.radio(
            "Load a sample profile from the Test Set or customize manually:",
            ["Median Player Profile", "Sample Test Diamond+ Player", "Sample Test Sub-Diamond Player"],
            horizontal=True,
        )

        X_test = pipeline_data["X_test"]
        if preset == "Sample Test Diamond+ Player":
            base_row = X_test.loc[y_test == 1].iloc[0].to_dict()
        elif preset == "Sample Test Sub-Diamond Player":
            base_row = X_test.loc[y_test == 0].iloc[0].to_dict()
        else:
            base_row = pipeline_data["X_train"].median().to_dict()

        input_values = {}
        cols = st.columns(3)
        for idx, feat in enumerate(FEATURE_NAMES):
            row_stats = NOTEBOOK_STATS.loc[NOTEBOOK_STATS["Feature"] == feat].iloc[0]
            min_v = float(row_stats["Min"])
            max_v = float(row_stats["Max"])
            default_v = float(base_row[feat])
            step_v = (max_v - min_v) / 200.0 if max_v > min_v else 0.0001
            with cols[idx % 3]:
                input_values[feat] = st.number_input(
                    feat,
                    min_value=0.0,
                    max_value=max_v * 1.5,
                    value=default_v,
                    step=step_v,
                    format="%.4f" if max_v < 1 else "%.2f",
                )

        input_df = pd.DataFrame([input_values])[FEATURE_NAMES]
        input_prep = pipeline_data["preprocessor"].transform(input_df)
        prob_diamond = float(pipeline_data["models"]["Logistic Regression"].predict_proba(input_prep)[0, 1])
        pred_class = int(prob_diamond >= threshold_slider)

        st.markdown("### 🔮 Prediction Result")
        res_c1, res_c2 = st.columns([1, 2])
        with res_c1:
            st.metric("Predicted Diamond+ Probability", f"{prob_diamond * 100:.2f}%", f"Threshold: {threshold_slider*100:.1f}%")
        with res_c2:
            if pred_class == 1:
                st.success(
                    f"**Predicted Tier: DIAMOND+ (`ŷ = 1`)** — Probability (`{prob_diamond:.4f}`) ≥ threshold (`{threshold_slider:.4f}`). Matchmaking action: Place in high-MMR calibration bracket / flag if account rank < Diamond."
                )
            else:
                st.info(
                    f"**Predicted Tier: SUB-DIAMOND (`ŷ = 0`)** — Probability (`{prob_diamond:.4f}`) < threshold (`{threshold_slider:.4f}`). Matchmaking action: Standard ladder placement."
                )
