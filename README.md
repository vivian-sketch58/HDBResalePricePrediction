# 🏠 End-to-End ML Pipelines for HDB Resale Price Prediction

An enterprise-grade, secure, and highly efficient machine learning pipeline designed to predict Housing & Development Board (HDB) flat resale prices in Singapore. This project delivers robust, data-driven price forecasts to bring transparency and certainty to the public housing market.

---

## 📌 Project Overview

Navigating the real estate market can be complex. This project automates the entire machine learning lifecycle - from raw data ingestion and secure preprocessing to model training, evaluation, and prediction - to accurately predict HDB resale prices. 

By transforming historical housing data into actionable insights, this pipeline supports:

* **Prospective Buyers:** Better budgeting and realistic price expectations
* **Current Owners:** Data-driven property valuation for informed selling decisions

## 🚀 Key Features

* **End-to-End Automation:** Fully integrated pipeline from data ingestion to prediction.
* **Modular Design:** Separation of data preparation, modeling, and execution (`main.py`)
* **Scalable & Efficient:** Supports parallel processing (e.g., `n_jobs=-1`)
* **Config-Driven:** Flexible parameter tuning via `config.yaml`
* **Reproducible:** Clean `.py` pipeline (converted from notebooks)

## ⚙️ Prerequisites & Installation

### 🔹 Prerequisites
* Python 3.11+
* Anaconda / Miniconda (recommended)

### 🔹 Key Libraries
* pandas
* numpy
* scikit-learn
* PyYAML

### 🔹 Setup Instructions

```bash
# 1. Clone the repository
git clone https://github.com/vivian-sketch58/HDBResalePricePrediction.git
cd HDBResalePricePrediction

# 2. Create and activate the environment (one-click, all packages pinned)
conda env create -f environment.yml
conda activate hdbenv

# To install only runtime dependencies (no pytest / seaborn):
# pip install -r requirements.txt

# To install runtime + dev/EDA dependencies:
# pip install -r requirements-dev.txt
```

## 📁 Project Repository Structure
```
HDBResalePricePrediction/
│
├── data/
│   └── resale_transactions.csv
│
├── src/
│   ├── config.yaml
│   ├── data_preparation.py
│   ├── model_training.py
│   └── reporting.py
│
├── tests/
│   ├── conftest.py
│   ├── test_data_preparation.py
│   ├── test_model_training.py
│   ├── test_reporting.py
│   ├── test_smoke.py
│   └── test_validate_config.py
│
├── .gitignore
├── eda.ipynb
├── environment.yml
├── main.py
├── requirements.txt
├── requirements-dev.txt
├── run.sh
└── README.md
```


## 🚀 Instructions for Executing the Pipeline

### 🔹 Step 1: Configure Parameters
Edit `config.yaml` to control:
* Input/output file paths
* Feature selection
* Model hyperparameters

### 🔹 Step 2: Run the Pipeline
```bash
python main.py --config src/config.yaml --output-dir outputs/

# Or use the helper script (sets the same defaults):
bash run.sh
```

### 🔹 Step 3: Output

All artifacts are written to `outputs/` (or the directory passed via `--output-dir`):

| File | Contents |
|---|---|
| `model_<name>.joblib` | Serialised best-model pipeline (reload with `joblib.load`) |
| `metrics.json` | Validation metrics for every candidate model |
| `predictions_test.csv` | y_true, y_pred, residual for the test set |
| `residual_summary.json` | Descriptive statistics of test residuals |
| `residual_analysis.png` | Residual histogram and residuals-vs-fitted scatter plot |
| `feature_importances.csv` | Full ranked feature importance table |
| `feature_importances.png` | Horizontal bar chart of top features |
| `run_config.json` | Config snapshot + best model name and hyperparameters |
| `run.log` | Full timestamped log of the run |

Run tests with:
```bash
python -m pytest tests/ -q
```


## 🔄 Logical Steps/Flow of the Pipeline

The pipeline follows a structured workflow:
1. **Data Loading**
    * Load raw dataset from CSV
2. **Data Preparation**
    * Drop duplicates
    * Handle missing values    
    * Encode categorical variables
    * Scale numerical features
3. **Feature Engineering**
    * Create derived features (e.g., storey_range, remaining_lease_months)
4. **Model Training**
    * Train regression models (i.e. Linear Regression, Ridge, and Lasso)
5. **Model Evaluation**
    * Evaluate using metrics such as RMSE and R²
6. **Prediction**
    * Generate resale price predictions


## 🔍 Key Findings from EDA

* Prevalence of mid-sized flats (3/4/5-room)
* Property values is broad spectrum with right-skewed (higher price properties that extend the tail )
* Resale listings are influenced by seasonal or market factors rather than a consistent monthly trend
* Location (town impact) is a strong price driver
* Remaining lease significantly affects price
* Larger floor area → higher resale value
* Categorical features (flat type, town) are highly influential

## 🧩Feature Handling

| Feature Type | Processing Method | Description                            |
| ------------ | ----------------- | -------------------------------------- |
| Numerical    | StandardScaler    | Normalize features for model stability |
| Categorical  | OneHotEncoder     | Convert nominal categories             |
| Ordinal      | OrdinalEncoder    | Encode ordered features (e.g., flat_type, story_level)               |
| Missing Data | Imputation | Handle null values  (e.g., town_name)                   |
| Engineered   | Custom Features   | e.g., remaining_lease_months   |


## 🤖 Model Choices

**Linear Regression**

Baseline model
Interpretable, simple and fast

**Ridge regression  (L2 Regularization)**
* Reduces overfitting by penalizing large coefficients
* Helps control overfitting, especially with many correlated features
* Handles multicollinearity effectively by distributing weights across correlated variables
* Improves generalization performance on validation/test data

**Lasso regression (L1 Regularization)**
* Performs automatic feature selection by shrinking some coefficients to zero
* Produces simpler and more interpretable models
* Useful when identifying the most important predictors
* Can reduce noise by eliminating irrelevant features

**Random Forest (ensemble, non-linear)**
* Captures non-linear relationships and feature interactions
* Provides feature importances via mean decrease in impurity
* Robust to outliers and skewed feature distributions
* Hyperparameters (n_estimators, max_depth, min_samples_leaf) tuned via grid search

### 👉 Models were selected to balance:
* Interpretability
* Performance
* Scalability


## 📈 Evaluation of Models

### 🔹 Evaluation Metrics Used

- **MAE (Mean Absolute Error)**  
  Average absolute difference between predicted and actual values  

- **MSE (Mean Squared Error)**  
  Average squared difference; penalizes larger errors more heavily  

- **RMSE (Root Mean Squared Error)**  
  Square root of MSE; interpretable in the same unit as the target variable  

- **R² Score**  
  Measures the proportion of variance in the target variable explained by the model  

### 🏆 Summary of Evaluation

The best model is selected automatically by comparing R² on the validation set. All candidate metrics are written to `outputs/metrics.json` after each run, and the winning model name and its hyperparameters are recorded in `outputs/run_config.json`.

## 🚀 Deployment Considerations

* **Scalability:**
    * Use batch or API-based inference
* **Performance:**
    * Optimize model loading and prediction latency
* **Integration:**
    * Can integrate with web apps (e.g., Flask, FastAPI)
* **Monitoring:**
    * Track model drift and retrain periodically
* **Security:**
    * Ensure safe handling of housing data



