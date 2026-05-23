# 🏏 AIPL 2026 — IPL Match Outcome Forecast

> A machine learning solution for the **AIPL 2026 Kaggle Competition** — predicting the 4-class outcome of IPL 2026 matches using historical ball-by-ball data from 2008 to 2025.

---

## 📌 Competition Overview

| Detail | Info |
|---|---|
| **Competition** | AIPL 2026 — IPL Match Outcome Forecast |
| **Platform** | Kaggle |
| **Metric** | Mean Columnwise Log Loss (lower is better) |
| **Baseline Score** | 1.3863 (uniform 0.25 prior) |
| **Task** | Predict 4-class match outcome probabilities |

### 4 Outcome Classes

| Class | Definition |
|---|---|
| `A_small` | Team A wins by ≤ 20 runs OR ≤ 5 wickets remaining |
| `A_big` | Team A wins by > 20 runs OR ≥ 6 wickets remaining |
| `B_small` | Team B wins by ≤ 20 runs OR ≤ 5 wickets remaining |
| `B_big` | Team B wins by > 20 runs OR ≥ 6 wickets remaining |

---

## 📁 Repository Structure

```
├── IPL_2026_Forecast.ipynb      ← Full ML pipeline notebook
├── submission.csv               ← Final submission file (53 rows)
├── README.md                    ← This file
```

---

## 📂 Dataset Files (from Kaggle)

| File | Description |
|---|---|
| `train_IPL.csv` | 272,704 rows × 38 cols — ball-by-ball data (2008–mid 2025) |
| `public_lb_matches.csv` | 48 held-out matches for public leaderboard scoring |
| `schedule.csv` | 5 future IPL 2026 fixtures (private leaderboard) |
| `sample_submission.csv` | 53-row submission template |

---

## 🔧 Pipeline Steps

### Step 1 — Data Loading
Load all 4 CSV files into pandas DataFrames.

### Step 2 — Data Cleaning
- Fixed team name inconsistencies across 17 seasons
  - `Delhi Daredevils` → `Delhi Capitals`
  - `Kings XI Punjab` → `Punjab Kings`
  - `Royal Challengers Bangalore` → `Royal Challengers Bengaluru`
  - `Rising Pune Supergiant` → `Rising Pune Supergiants`
- Canonicalized venue names (e.g. `Feroz Shah Kotla` → `Arun Jaitley Stadium`)
- Collapsed 272K ball-level rows → 1 row per match using `groupby`
- Removed ties and no-result matches (~21 matches)
- Final: **1,124 labelable matches**

### Step 3 — Label Derivation
Derived 4-class labels from match outcomes:
```python
# Batting first team won → check run margin
A_small = margin <= 20 runs
A_big   = margin >  20 runs

# Chasing team won → check wickets remaining
B_small = wickets_remaining <= 5
B_big   = wickets_remaining >= 6
```

Label distribution:
| Label | Count | % |
|---|---|---|
| B_big | 401 | 35.7% |
| A_big | 273 | 24.3% |
| A_small | 240 | 21.4% |
| B_small | 210 | 18.7% |

### Step 4 — Feature Engineering
All features are **pre-match only** (no data leakage):

| Feature | Description |
|---|---|
| `bf_win_rate` | Team A's historical win rate batting first |
| `bs_win_rate` | Team B's historical win rate chasing |
| `overall_wr_a/b` | Each team's overall win rate |
| `strength_diff` | overall_wr_a − overall_wr_b |
| `h2h_wr` | Head-to-head win rate between the two teams |
| `venue_bf_wr` | Bat-first win rate at this specific venue |
| `venue_toss_wr` | Toss winner win rate at this venue |
| `venue_count` | Total matches played at this venue |
| `form_a / form_b` | Each team's win rate in last 5 matches |
| `toss_dec_bat` | Did toss winner choose to bat? (1=yes) |
| `toss_is_batfirst` | Did toss winner end up batting first? |
| `month` | Match month (IPL runs March–May) |
| Encoded columns | Team names, venue, city (LabelEncoded) |

**Columns intentionally excluded (data leakage):**
`Innings Runs`, `Innings Wickets`, `Target Score`, `Runs to Get`,
`Balls Remaining`, `Chased Successfully`, `Bowler Runs Conceded`,
`Total Batter Runs`, `Batter Balls Faced`

### Step 5 — Model Training
- **Algorithm:** XGBoost Classifier
- **Validation:** 5-Fold Stratified Cross-Validation
- **Metric:** Log Loss

```python
XGBClassifier(
    n_estimators     = 300,
    max_depth        = 4,
    learning_rate    = 0.05,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    eval_metric      = 'mlogloss',
    random_state     = 42,
    n_jobs           = -1
)
```

### Step 6 — Probability Calibration
Raw XGBoost probabilities are clipped to avoid overconfident predictions:
```python
def calibrate(probs):
    probs = np.clip(probs, 0.05, 0.85)
    return probs / probs.sum()
```
This keeps max probability between **0.75–0.85**, reducing log loss when the model is wrong.

### Step 7 — Predictions
- **Public LB (48 matches):** Toss is known → predict directly
- **Schedule (5 matches):** Toss unknown → average 4 toss scenarios

### Step 8 — Submission
Final `submission.csv` has **53 rows × 5 columns** with all probabilities summing to 1.0.

---

## 📊 Visualizations

Three charts are generated in the notebook:

**1. Team Win Rates**
- Overall win rate for all 10 active IPL teams
- Batting first vs chasing win rate comparison
- Gold line marks the 60% confidence threshold

**2. Home Ground Win Rates**
- Each team's win % at their home stadium
- CSK (67.1%), RR (62.3%), MI (61.8%) lead at home

**3. Match Predictions**
- 4-class probability bar chart for all 7 predicted matches
- 60% rule: team predicted as winner only if win probability ≥ 60%

---

## 🏆 Match Predictions (60% Rule)

A team is predicted as winner **only if their win probability ≥ 60%**. Otherwise the match is marked as **Unpredictable**.

| Match | Team A % | Team B % | Verdict |
|---|---|---|---|
| MI vs GT | 50.0% | 50.0% | ❓ Unpredictable |
| CSK vs KKR | 72.9% | 27.1% | ✅ CSK wins |
| CSK vs GT (T01) | 45.7% | 54.3% | ❓ Unpredictable |
| SRH vs RCB (T02) | 55.5% | 44.5% | ❓ Unpredictable |
| LSG vs PBKS (T03) | 53.8% | 46.2% | ❓ Unpredictable |
| MI vs RR (T04) | 67.3% | 32.7% | ✅ MI wins |
| KKR vs DC (T05) | 75.8% | 24.2% | ✅ KKR wins |

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| `pandas` | Data loading, cleaning, feature engineering |
| `numpy` | Numerical operations, probability calibration |
| `scikit-learn` | LabelEncoder, cross-validation, metrics |
| `xgboost` | Main classification model |
| `matplotlib` | Visualizations |

---

## 🚀 How to Run

1. Clone the repository
```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

2. Install dependencies
```bash
pip install pandas numpy scikit-learn xgboost matplotlib
```

3. Download dataset files from Kaggle and place them in the same folder

4. Open and run the notebook
```bash
jupyter notebook IPL_2026_Forecast.ipynb
```

5. Run all cells top to bottom (**Kernel → Restart & Run All**)

---

## 📈 Score Benchmarks

| Model | Log Loss |
|---|---|
| Uniform 0.25 (baseline) | 1.3863 |
| Class-prior baseline | 1.32 – 1.35 |
| This model (CV) | ~1.47 |
| Strong ML model target | 0.95 – 1.10 |

---

## 💡 Key Learnings

- **Data leakage is the #1 risk** in sports ML — post-match cumulative columns like `Innings Runs` must never be used as features
- **Probability calibration matters** — clipping overconfident predictions (>0.85) significantly reduces log loss when the model is wrong
- **T20 cricket is high variance** — even professional models achieve only 1.10–1.20 log loss; 4 out of 7 matches were genuinely unpredictable
- **Head-to-head win rate** was the single most important feature, followed by venue bat-first win rate

---

## 👤 Author

Komalnath Vuppala
- Kaggle: [komalnathvuppala(https://www.kaggle.com/)](https://www.kaggle.com/komalnathvuppala)


---

*Built as part of the AIPL 2026 Kaggle Competition — IPL 19 (March 28 – May 31, 2026)*
