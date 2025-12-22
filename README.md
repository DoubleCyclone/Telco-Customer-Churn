# Telco Customer Churn Prediction

A machine learning project to predict customer churn for a telecommunications company using Logistic Regression, Random Forest, and XGBoost models.

## 📊 Project Overview

Customer churn (when customers stop doing business with a company) is a critical business metric. This project analyzes customer behavior patterns and builds predictive models to identify customers at risk of churning, enabling proactive retention strategies.

**Key Objective:** Develop a model that accurately predicts which customers are likely to churn, prioritizing recall to catch as many potential churners as possible.

---

## 📁 Dataset

- **Source:** [Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn/data) from Kaggle
- **Size:** 7,043 customers with 21 features
- **Target Variable:** Churn (Yes/No)
- **Class Distribution:** 27% churned, 73% retained (imbalanced dataset)

### Features Include:
- **Customer Demographics:** Gender, Senior Citizen status, Partner, Dependents
- **Account Information:** Tenure, Contract type, Payment method, Paperless billing
- **Services:** Phone service, Internet service, Online security, Tech support, Streaming services
- **Charges:** Monthly charges, Total charges

---

## 🔍 Exploratory Data Analysis

### Churn Distribution
![Churn Distribution](images/churn_distribution.png)

*27% of customers churned in the dataset, indicating a significant business problem requiring attention.*

### Feature Distributions by Churn Status
![Feature Distributions](images/feature_distributions.png)
*Categorical features plotted by churn status reveal distinct patterns in customer behavior.*

### Correlation Analysis
![Correlation Heatmap](images/correlation_heatmap.png)

**Key Findings:**
- **Top Churn Risk Factors (Positive Correlation):**
  - Month-to-month contract: +0.41
  - No online security: +0.34
  - No tech support: +0.34
  - Fiber optic internet: +0.31
  - Electronic check payment: +0.30

- **Churn Prevention Factors (Negative Correlation):**
  - tenure: -0.35
  - Two-year contract: -0.30
  - Anything that mentions "No internet service": -0.23

---

## 🛠️ Data Preprocessing

### 1. Missing Data Handling
- **TotalCharges:** 11 empty values identified, all corresponding to customers with 0 tenure (new customers)
- **Solution:** Filled with 0 to represent no charges accumulated yet

### 2. Feature Encoding
- **Binary features** (Yes/No): Label encoded to 1/0
- **Multi-category features** (Contract, Internet Service, Payment Method): One-hot encoded
- **SeniorCitizen:** Converted from 0/1 to Yes/No for consistency

### 3. Multicollinearity Elimination
- Merged "No internet service" categories into "No" for internet-dependent features
- Merged "No phone service" into "No" for phone-dependent features
- **Dropped TotalCharges:** Redundant feature (tenure × MonthlyCharges), correlation of 0.83 with tenure

### 4. Feature Scaling
- Applied **StandardScaler** to numerical features (tenure, MonthlyCharges)
- Fitted on training data only to prevent data leakage
- One-hot encoded features left unscaled (already 0/1)

---

## 🧪 Feature Engineering

### Created Features:
1. **tenure_bin:** Categorical bins to capture non-linear customer lifecycle patterns
   - Very New (0-12 months): +0.32 correlation with churn ✅
   - New (12-24 months)
   - Established (24-36 months)
   - Loyal (36-48 months)
   - Very Loyal (48+ months): -0.27 correlation with churn ✅

### Attempted but Dropped:
- **has_any_protection:** Binary indicator for any security/support service (-0.06 correlation, not useful)
- **total_services:** Count of all services (-0.07 correlation, not useful)

**Result:** Tenure binning successfully captured non-linear customer lifecycle effects, validated by strong correlations with churn.

---

## 🤖 Model Building

### Data Split
- **Training:** 60% (4,226 samples)
- **Validation:** 20% (1,409 samples)
- **Test:** 20% (1,408 samples)
- Stratified sampling to maintain 27/73 churn distribution

### Models Trained
1. **Logistic Regression**
2. **Random Forest Classifier**
3. **XGBoost Classifier**

### Hyperparameter Tuning
Used **GridSearchCV** with 5-fold cross-validation, optimizing for **AUC-ROC score**

#### Logistic Regression
- C: [0.001, 0.01, 0.1, 1, 10, 100]
- Penalty: ['l1', 'l2']
- Solver: ['liblinear', 'saga']
- **Best Parameters:** C=1, penalty='l2', solver='liblinear'

#### Random Forest
- n_estimators: [100, 200, 300]
- max_depth: [10, 20, 30]
- min_samples_split: [2, 5, 10]
- min_samples_leaf: [1, 2, 4]
- **Best Parameters:** n_estimators=200, max_depth=20, min_samples_split=5, min_samples_leaf=2

#### XGBoost
- learning_rate: [0.01, 0.05, 0.1, 0.2]
- max_depth: [3, 5, 7, 9]
- n_estimators: [100, 200, 300]
- subsample: [0.8, 0.9, 1.0]
- colsample_bytree: [0.8, 0.9, 1.0]
- **Best Parameters:** learning_rate=0.1, max_depth=5, n_estimators=200, subsample=0.9, colsample_bytree=0.8

---

## 📈 Results

### Validation Set Performance (Threshold = 0.3)

| Model | Accuracy | Precision | Recall | F1 Score | AUC-ROC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.639 | 0.417 | 0.904 | 0.571 | 0.838 |
| Random Forest | 0.667 | 0.436 | 0.877 | 0.583 | 0.837 |
| **XGBoost** | **0.644** | **0.421** | **0.910** | **0.575** | **0.840** |

**XGBoost selected as best model based on highest AUC-ROC score (0.840)**

### Confusion Matrices (Validation Set)
![Confusion Matrices](images/confusion_matrices.png)

### ROC Curves Comparison
![ROC Curves](images/roc_curves.png)
*All three models show strong performance with AUC scores above 0.83. XGBoost achieves the highest AUC of 0.840.*

### Feature Importance
![Feature Importance](images/feature_importance.png)

**Top 5 Most Important Features (XGBoost):**
1. **tenure:** Customer lifetime with company
2. **MonthlyCharges:** Monthly billing amount
3. **Contract_Month-to-month:** Short-term contract indicator
4. **Contract_Two year:** Long-term contract indicator
5. **tenure_bin_Very New:** New customer indicator (engineered feature)

The engineered tenure bins appear in top features, validating the feature engineering approach.

---

## 🎯 Final Test Set Results

**Model:** XGBoost with threshold = 0.3

| Metric | Score |
|--------|-------|
| **AUC-ROC** | **0.847** |
| **Accuracy** | 0.658 |
| **Precision** | 0.432 |
| **Recall** | 0.922 |
| **F1 Score** | 0.588 |

### Test Set Confusion Matrix
![Test Confusion Matrix](images/test_confusion_matrix.png)

**Business Interpretation:**
- Model catches **92.2% of churners** (high recall)
- For every 100 customers predicted to churn:
  - 43 actually churn (precision)
  - 57 are false alarms (acceptable trade-off)
- **Business value:** Enables proactive retention efforts for high-risk customers

---

## 💡 Business Insights

### Key Churn Drivers:
1. **Contract Type:** Month-to-month contracts have 41% higher churn risk than long-term contracts
2. **Customer Tenure:** New customers (0-12 months) are at highest risk
3. **Internet Service:** Fiber optic customers churn at higher rates—investigate service quality or pricing
4. **Support Services:** Customers with online security and tech support are less likely to churn
5. **Payment Method:** Electronic check users show higher churn rates

### Recommendations:
1. **Target new customers (0-12 months)** with onboarding programs and engagement campaigns
2. **Incentivize long-term contracts** (1-2 years) through discounts or loyalty programs
3. **Investigate fiber optic service quality** and pricing to reduce dissatisfaction
4. **Promote add-on services** (online security, tech support) as retention tools
5. **Encourage automatic payment methods** to reduce friction
6. **Deploy model in production** to score customers monthly and trigger retention campaigns for high-risk segments

### Business logic:

- If customer lifetime value = $500
- Retention campaign cost = $50
- You save: $500 - $50 = $450 per actual churner caught
- False alarm cost: $50 wasted

### ROI calculation per 100 predicted churners:

- 43 actual churners saved: 43 × $450 = $19,350 gained
- 57 false alarms: 57 × $50 = $2,850 wasted
- Net benefit: $16,500 per 100 customers targeted
- ROI: 576%!

---

## 🔧 Technologies Used

- **Python 3.x**
- **Libraries:**
  - Data Manipulation: `pandas`, `numpy`
  - Visualization: `matplotlib`, `seaborn`
  - Machine Learning: `scikit-learn`, `xgboost`
  - Environment: Google Colab

---

## 📂 Project Structure

```
telco-customer-churn/
│
│
├── notebooks/
│   └── telco_customer_churn.ipynb
│
├── images/
│   ├── churn_distribution.png
│   ├── feature_distributions.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrices.png
│   ├── roc_curves.png
│   ├── feature_importance.png
│   └── test_confusion_matrix.png
│
└── README.md
```

---

## 🚀 How to Run

1. **Download the dataset:**
   - Download from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn/data)
   - Upload to Google Drive in any directory

2. **Run the notebook:**
   - Open `telco_customer_churn.ipynb` in Jupyter or Google Colab
   - Change the dataset directory in the cell that loads it if it is different
   - Execute cells sequentially

---

## 📊 Key Learnings

1. **Feature Engineering Impact:** Tenure binning successfully captured non-linear customer lifecycle patterns, appearing in top 5 most important features
2. **Threshold Selection:** Default 0.5 threshold not optimal for imbalanced churn prediction—lowering to 0.3 improved recall by ~25%
3. **AUC-ROC vs Confusion Matrix:** AUC-ROC is threshold-independent and better for model selection; confusion matrices are threshold-dependent
4. **Class Imbalance Handling:** Class weights (`class_weight='balanced'` for RF/LR, `scale_pos_weight` for XGBoost) effectively handled 27/73 split without SMOTE
5. **Multicollinearity Matters:** Removing redundant features (TotalCharges, "No internet service" duplicates) improved model interpretability
6. **Business Context Drives Metrics:** Prioritizing recall over precision aligns with business reality that losing customers is costlier than false alarms

---

## 📝 Future Improvements

- [ ] **Cost-Sensitive Learning:** Incorporate actual business costs (CLV, retention campaign costs) into model optimization
- [ ] **Advanced Feature Engineering:** 
   - [ ] Customer engagement scores
   - [ ] Service usage patterns
   - [ ] Pricing tier analysis
- [ ] **Ensemble Methods:** Stack multiple models for improved performance
- [ ] **Temporal Analysis:** Analyze churn patterns over time if historical data available
- [ ] **Explainability:** Add SHAP values for individual customer predictions to guide retention strategies
- [ ] **A/B Testing:** Deploy model in production and measure actual retention lift
- [ ] **Real-time Scoring:** Build API for real-time churn risk scoring

---

## 👤 Author

**Your Name**
- GitHub: [@DoubleCyclone]([https://github.com/yourusernam](https://github.com/DoubleCyclone)e)
- LinkedIn: [LinkedIn Profile](https://www.linkedin.com/in/umut-bekdemir-803a2825a/)
- Email: <umut.bekdemir29@gmail.com>

---

## 🙏 Acknowledgments

- Dataset provided by [IBM Sample Data Sets](https://www.kaggle.com/datasets/blastchar/telco-customer-churn/data)
- Inspired by real-world business churn prediction challenges
- Built as a portfolio project demonstrating end-to-end ML workflow

---

## ⭐ If you found this project helpful, please consider giving it a star!
