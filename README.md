
<div align="center">

# 🏦 Portuguese Bank Marketing

### AI-Powered Customer Subscription Prediction & Campaign Analytics

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit_Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-FF6600?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

*Transforming historical marketing campaign data
into predictive insights.*

</div>

---

## 📌 Project Overview

Portuguese Bank Marketing (PRCP-1000) is an
end-to-end data science capstone project that
analyzes historical marketing campaigns conducted
by a Portuguese banking institution.

The project applies exploratory data analysis,
machine learning classification, class imbalance
handling, hyperparameter tuning and interactive
visualization to estimate whether a customer
will subscribe to a term deposit.

It includes both a comprehensive Jupyter Notebook
and a Streamlit-based prediction application.

---

## 💼 Business Problem

Traditional marketing campaigns may contact many
customers who are unlikely to subscribe to a product.

This can increase the cost of marketing campaigns
and reduce operational efficiency.

The project explores how historical customer,
campaign and economic data can support customer
subscription prediction and campaign planning.

---

## 📊 Project Highlights

| Component | Details |
|---|---|
| Project ID | PRCP-1000 |
| Problem Type | Binary Classification |
| Original Records | 41,188 |
| Cleaned Records | 41,176 |
| Duplicate Records Removed | 12 |
| Predictive Features | 19 |
| Training Records | 32,940 |
| Testing Records | 8,236 |
| Primary Model | Tuned XGBoost |
| Test Accuracy | 90.00% |
| Test ROC-AUC | 81.53% |
| Application Framework | Streamlit |

---

## 🎯 Project Objectives

- Perform data cleaning and exploratory analysis.
- Analyze customer subscription patterns.
- Identify relevant marketing and economic features.
- Prevent information leakage.
- Compare multiple classification algorithms.
- Investigate class imbalance.
- Perform hyperparameter optimization.
- Evaluate prediction thresholds.
- Develop an interactive prediction interface.
- Generate business-oriented analytical insights.

---

## 📁 Dataset Information

The project uses the Portuguese Bank Marketing
dataset, containing historical banking campaigns
conducted between May 2008 and November 2010.

### Dataset Overview

| Parameter | Value |
|---|---:|
| Original Records | 41,188 |
| Cleaned Records | 41,176 |
| Subscribed Customers | 4,639 |
| Non-Subscribed Customers | 36,537 |
| Subscription Rate | 11.27% |

### Feature Categories

| Category | Features |
|---|---|
| Demographics | Age, job, marital status, education |
| Banking Information | Credit default, housing loan, personal loan |
| Campaign Information | Contact method, month, weekday, campaign contacts |
| Previous Campaign | Days since previous contact, previous contacts, outcome |
| Economic Indicators | Employment variation rate, consumer price index, consumer confidence index, Euribor rate, employment indicator |
| Target | Subscription status (`y`) |

### Target Variable

- `0` — No subscription
- `1` — Subscription

---

## 🧹 Data Cleaning & Preprocessing

The preprocessing workflow includes:

- Removing 12 exact duplicate records.
- Checking missing values.
- Examining unknown categorical values.
- Encoding the binary target.
- Separating numerical and categorical features.
- One-hot encoding categorical inputs.
- Standardizing numerical features.
- Creating preprocessing pipelines.

Unknown categorical values are retained as
categories where applicable.

### Data Leakage Prevention

The `duration` feature represents the length
of a marketing call.

Since the call duration is only known after
the call takes place, it is excluded from
the main predictive model.

This makes the prediction scenario more
realistic for pre-call campaign planning.

Further validation of feature availability
at the intended prediction time is recommended.

---

## 📈 Exploratory Data Analysis

The notebook contains visualizations and
analytical comparisons covering:

- Customer age distribution
- Subscription class distribution
- Job categories
- Marital status
- Education levels
- Previous campaign outcomes
- Contact methods
- Monthly campaign performance
- Day-of-week analysis
- Number of campaign contacts
- Previous contact history
- Economic indicators
- Feature relationships
- Call duration and information leakage

### Key Analytical Findings

- The subscription target is highly imbalanced.
- Subscription rates vary across customer segments.
- Previous campaign outcomes provide useful context.
- Contact method and campaign period influence
  observed historical subscription patterns.
- Accuracy alone is insufficient for model selection.

These findings describe historical associations,
not necessarily causal relationships.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Ensemble Learning | Random Forest, Histogram Gradient Boosting |
| Advanced Classification | XGBoost |
| Preprocessing | ColumnTransformer, OneHotEncoder, StandardScaler |
| Hyperparameter Tuning | GridSearchCV |
| Cross-Validation | StratifiedKFold |
| Interactive Notebook | ipywidgets |
| Web Application | Streamlit |
| Model Serialization | Joblib |
| Development | Jupyter Notebook |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Bank Marketing Dataset] --> B[Data Cleaning]
    B --> C[Exploratory Data Analysis]
    C --> D[Feature Selection]
    D --> E[Remove Call Duration]
    E --> F[Stratified Train-Test Split]
    F --> G[Preprocessing Pipeline]
    G --> H[Classifier Training]
    H --> I[Class Weighting Experiments]
    H --> J[GridSearchCV Optimization]
    I --> K[Threshold Analysis]
    J --> L[Model Evaluation]
    K --> L
    L --> M[Model Comparison]
    M --> N[Saved XGBoost Pipeline]
    N --> O[Streamlit Application]
    A --> P[Marketing Analytics Dashboard]
```

---

## 🔬 Training & Evaluation Strategy

The dataset is divided using a stratified
80:20 train-test split.

| Dataset | Records |
|---|---:|
| Training Set | 32,940 |
| Testing Set | 8,236 |

Stratification preserves the approximate
subscription rate across both datasets.

Preprocessing is fitted using training data.

The XGBoost tuning experiment uses three-fold
stratified cross-validation on the training set.

---

## 🧠 Machine Learning Models

The main comparison evaluates:

1. Logistic Regression
2. Random Forest
3. Histogram Gradient Boosting
4. Original XGBoost
5. Tuned XGBoost

Additional experiments investigate weighted
XGBoost and prediction threshold selection.

---

## 📊 Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 89.83% | 65.00% | 21.01% | 31.76% | 80.04% |
| Random Forest | 89.40% | 55.62% | 29.31% | 38.39% | 78.43% |
| Histogram Gradient Boosting | 89.96% | 63.91% | 25.00% | 35.94% | 81.41% |
| Original XGBoost | 89.81% | 62.26% | 24.35% | 35.01% | 81.09% |
| **Tuned XGBoost** | **90.00%** | 64.86% | 24.46% | 35.52% | **81.53%** |

Tuned XGBoost achieved the highest recorded
accuracy and ROC-AUC in the main comparison.

Random Forest achieved higher recall and
F1-score than the tuned XGBoost configuration.

Model selection should therefore consider
the intended operating objective rather
than accuracy alone.

---

## ⚖️ Class Imbalance Analysis

Only 11.27% of the cleaned dataset consists
of customers who subscribed.

A simple majority-class prediction would
already achieve approximately 88.73% accuracy.

To investigate this limitation, the notebook
implements weighted XGBoost.

### Weighted XGBoost

The positive-class weight is calculated using
the ratio of negative to positive training samples.

Recorded class weight: **7.88**

| Metric | Weighted XGBoost |
|---|---:|
| Accuracy | 84.45% |
| Precision | 38.77% |
| Recall | 65.62% |
| F1-score | 48.74% |
| ROC-AUC | 81.17% |

Class weighting substantially improves recall,
while reducing precision and accuracy.

---

## 🎯 Prediction Threshold Optimization

Different decision thresholds are evaluated
using the weighted XGBoost model.

| Threshold | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| 0.30 | 56.10% | 18.27% | 83.41% | 29.98% |
| 0.40 | 76.77% | 28.94% | 72.95% | 41.44% |
| 0.50 | 84.45% | 38.77% | 65.62% | 48.74% |
| 0.60 | 87.45% | 45.75% | 61.42% | 52.44% |
| **0.65** | **88.14%** | **47.87%** | **59.27%** | **52.96%** |
| 0.70 | 88.56% | 49.34% | 56.47% | 52.66% |

The 0.65 threshold achieved the highest
recorded F1-score among the tested thresholds.

These are exploratory test-set threshold results.
A separate validation set should be used to
select a threshold before independent evaluation.

---

## ⚙️ Hyperparameter Optimization

GridSearchCV evaluates XGBoost configurations
using ROC-AUC as the optimization metric.

### Best Recorded Parameters

| Parameter | Value |
|---|---:|
| n_estimators | 200 |
| max_depth | 5 |
| learning_rate | 0.03 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |

Cross-validation configuration:

- 3 stratified folds
- 8 parameter combinations
- 24 model fits

Best recorded cross-validation ROC-AUC:
**0.7993**

---

## 🔍 Model Evaluation

The project uses:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Classification reports
- Confusion matrix visualizations
- Feature importance analysis

The primary model is saved as:

`xgboost_bank_marketing.pkl`

The reported performance belongs to the
recorded notebook evaluation and has not
been independently reproduced.

---

## 🖥️ Streamlit Application

The application provides three main modules.

### 1. Marketing Analytics Dashboard

- Total campaign records
- Subscription and non-subscription counts
- Overall subscription rate
- Subscription distribution charts
- Contact method analysis
- Monthly campaign performance

### 2. Customer Prediction

- Customer demographic inputs
- Banking information
- Historical campaign inputs
- Economic indicators
- Estimated subscription probability
- Predicted subscription category
- Visual probability indicator

### 3. Model Performance

- Recorded test accuracy
- ROC-AUC
- Recall
- Model limitations and evaluation warnings

The notebook additionally includes an
interactive sample customer explorer.

---

## 📁 Repository Structure

```text
Portuguese-Bank-Marketing/
├── README.md
├── portuguese_bank_marketing.ipynb
├── bank-additional-full.csv
├── xgboost_bank_marketing.pkl
└── app.py
```

### Project Resources

- [Machine Learning Notebook](portuguese_bank_marketing.ipynb)
- [Streamlit Application](app.py)
- [Dataset](bank-additional-full.csv)
- [Saved Model](xgboost_bank_marketing.pkl)

---

## 🚀 Installation & Execution

### 1. Clone the Repository

```bash
git clone https://github.com/Saiyaswin/Portuguese-Bank-Marketing.git
cd Portuguese-Bank-Marketing
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn
pip install scikit-learn xgboost joblib
pip install streamlit ipywidgets notebook
```

### 4. Run the Notebook

```bash
jupyter notebook portuguese_bank_marketing.ipynb
```

Ensure that dataset paths match the location
of the included CSV file.

### 5. Run the Streamlit Application

The existing app.py expects the dataset at:

```text
Data/bank-additional/bank-additional-full.csv
```

The repository currently stores the CSV file
at its root.

For the complete dashboard to load,
create the expected directory and copy
the included CSV into that location,
or update DATA_PATH in app.py appropriately.

Launch the application:

```bash
streamlit run app.py
```

Local URL:

http://localhost:8501

The public repository installation and
application execution have not been
independently tested.

Only load serialized model artifacts from
trusted sources.

---

## 💡 Business Insights

The project demonstrates how predictive
analytics could support:

- Customer segmentation.
- Historical campaign analysis.
- Outreach prioritization.
- Comparison of contact strategies.
- Evaluation of repeated customer contacts.
- Precision-recall trade-off analysis.
- Campaign performance monitoring.

Predictions should be independently validated
before being used in real marketing campaigns.

---

## ⚠️ Known Issues & Limitations

- The subscription target is highly imbalanced.
- The primary model has relatively low recall.
- Historical records cover 2008–2010.
- Future marketing patterns may differ.
- Threshold exploration reused the test dataset.
- Random train-test splitting does not establish
  performance on genuinely future campaigns.
- The Streamlit dataset path requires adjustment.
- Dependency versions are not currently pinned.
- Model probabilities are not independently
  validated for calibration.
- Fairness and privacy assessments are required
  before operational use.

This project is an educational prototype,
not a production banking decision system.

---

## 🔮 Future Enhancements

- Introduce chronological validation.
- Use a separate threshold-validation dataset.
- Evaluate probability calibration.
- Improve minority-class recall.
- Evaluate fairness across customer segments.
- Add a reproducible requirements.txt file.
- Improve dataset path portability.
- Add automated application tests.
- Include application screenshots.
- Implement model monitoring.

---

## 📚 Skills Demonstrated

- Exploratory Data Analysis
- Data Cleaning and Preprocessing
- Binary Classification
- Class Imbalance Handling
- Ensemble Learning
- Gradient Boosting
- Hyperparameter Tuning
- Threshold Optimization
- Model Evaluation
- Feature Importance Analysis
- Business Analytics
- Streamlit Application Development

---

## 📖 Dataset Attribution

Bank Marketing Dataset — UCI Machine Learning
Repository.

Based on historical marketing campaigns
conducted by a Portuguese banking institution.

Dataset reference:
https://archive.ics.uci.edu/dataset/222/bank+marketing

---

## 👨‍💻 Author

<div align="center">

### Vechham Sai Yaswin

**Data Science Consultant Intern | AI & ML Graduate**

[![GitHub](https://img.shields.io/badge/GitHub-Saiyaswin-181717?style=for-the-badge&logo=github)](https://github.com/Saiyaswin)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/vechhamsaiyaswin/)

*Connecting machine learning with business analytics.*

© 2026 Vechham Sai Yaswin

</div>
