# StarCraft II High-Tier Competitive Player Detection

Predicting **Diamond+ competitive league placement (`LeagueIndex >= 5`)** in *StarCraft II* exclusively from **in-game behavioral telemetry** (APM, hotkey usage, minimap awareness, and Perception-Action Cycles) using a leakage-free Scikit-Learn pipeline and an interactive Streamlit web application.

---

## Project Overview & Business Framing

* **Target Variable (`y`):** Binary classification predicting whether a player belongs to **Diamond League or higher (`LeagueIndex >= 5`, `44.68%` positive class)** vs. sub-Diamond leagues (`55.32%`).
* **Strict Behavioral Scope:** Predictions rely solely on **15 in-game action metrics**, excluding self-reported demographics (`Age`, `HoursPerWeek`, `TotalHours`) and match identifiers (`GameID`).
* **Real-World Use Cases:**
  * **Automated Matchmaking Calibration:** Rapidly places new accounts into their true skill bracket after a short placement series.
  * **Smurf Detection System:** Flags high-skill Diamond+ players (`y = 1`) intentionally competing in lower-ranked lobbies (`LeagueIndex < 5`).

---

## Methodology & Anti-Leakage Architecture

1. **Data Audit & Deduplication (`3,395` → `3,394` rows):**
   * Parsed `?` entries as `NaN` (168 missing values isolated exclusively in excluded demographic columns).
   * Identified and removed 1 exact predictor duplicate (`GameID 4064` & `4075`) prior to splitting to prevent cross-split leakage.
2. **Stratified Splitting (`60% / 20% / 20%`):**
   * **Train:** `2,036` samples | **Validation:** `679` samples | **Frozen Test:** `679` samples (`random_state=42`).
3. **Leakage-Free Preprocessing Pipeline:**
   * `SimpleImputer(strategy="median")` + `StandardScaler()` fitted strictly on the training set.
4. **Model Selection & Threshold Optimization:**
   * Benchmarked models on Validation using **Average Precision (AP)** and tuned the probability threshold ($\tau = 0.4085$) to maximize the Validation F1-score before evaluating once on the frozen Test set.

---

## Key Results

| Model | Validation AP | Test AP | Test Precision ($\tau=0.4085$) | Test Recall ($\tau=0.4085$) | Test F1 ($\tau=0.4085$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Selected)** | **0.8739** | **0.8502** | **0.7357** | **0.8086** | **0.7704** |
| Decision Tree (`max_depth=5`) | 0.7840 | — | — | — | — |
| Dummy Baseline (`prior`) | 0.4477 | 0.4462 | — | — | — |

* Lowering the decision threshold from `0.5000` to `0.4085` captures **19 additional Diamond+ players** on the Test set (`Recall`: `74.59% → 80.86%`), reducing false negatives in smurf detection and placement calibration.

---

## Quickstart & Local Setup

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/starcraft2-skill-tier-prediction.git
cd starcraft2-skill-tier-prediction
```

### 2. Install dependencies
```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn
```

### 3. Run the Streamlit dashboard
Place `skillcraft.csv` in the root directory (or upload it directly via the sidebar in the app) and run:
```bash
streamlit run app-v2.py
```

---

## Repository Structure

```text
├── app-v2.py          # Interactive Streamlit application (EDA, evaluation & real-time simulator)
├── skillcraft.csv     # StarCraft II SkillCraft1 Master Table dataset (optional local placement)
└── README.md          # Project documentation
```

---

## Tech Stack

* **Language:** Python 3.14
* **Machine Learning:** Scikit-Learn (`Pipeline`, `LogisticRegression`, `DecisionTreeClassifier`, `DummyClassifier`)
* **Data & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
* **Web App:** Streamlit
