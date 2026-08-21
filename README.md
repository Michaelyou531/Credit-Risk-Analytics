# Credit Risk Analytics

## Project Overview

This project develops an end-to-end credit risk analytics workflow using the **Home Credit Default Risk** dataset. The objective is not only to predict whether a borrower may default, but also to interpret predicted default probabilities, compare alternative modeling strategies, segment customers by risk level, and translate model outputs into practical lending decisions.

The project focuses on a **risk analytics perspective rather than pure machine learning optimization**. Particular attention is given to model interpretability, class imbalance, classification thresholds, probability-based risk measurement, and business implications.

---

## Business Objective

Credit institutions need to identify borrowers with elevated default risk while avoiding unnecessary rejection of reliable customers.

This project addresses four main questions:

* How effectively can borrower characteristics distinguish default risk?
* How does class imbalance affect credit risk classification?
* What trade-offs arise between identifying more defaulters and generating more false positives?
* How can predicted default probabilities be converted into actionable risk segments and lending strategies?

---

## Dataset

This project uses data from the **Home Credit Default Risk** competition hosted by Home Credit Group on Kaggle.

**Original source:** [Home Credit Default Risk — Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data)

The main dataset used in this analysis is:

* `application_train.csv` — the primary application-level training dataset containing borrower characteristics and the binary `TARGET` variable.

The target variable is defined as:

* `TARGET = 0`: Non-default customer
* `TARGET = 1`: Default customer

Default cases account for approximately **8% of observations**, creating a significant class imbalance that must be considered during model evaluation.

The dataset contains borrower information including:

* Income and credit amount
* Loan annuity
* Employment history
* Age and household characteristics
* Education and income type
* Housing information
* Employment organization
* External credit-related indicators

The original dataset is **not redistributed in this repository**. It can be obtained directly from the official Kaggle competition page.

After downloading, place `application_train.csv` under:

```text
data/raw/application_train.csv
```

The data is subject to the original Kaggle competition rules and terms of use.

---

## Analysis Workflow

The project follows a structured credit risk analytics process.

1. **Data Audit**

   * Dataset structure and data types
   * Missing values and duplicate records
   * Target distribution
   * Initial data quality checks

2. **Exploratory Data Analysis**

   * Distribution of numerical and categorical variables
   * Default patterns across borrower characteristics
   * Identification of unusual values and potential data-quality issues

3. **Feature Engineering**

   * Treatment of anomalous employment values
   * Age and employment duration transformation
   * Credit-to-income and annuity-to-income ratios
   * Income per household member
   * Additional credit affordability indicators
   * Numerical scaling and categorical one-hot encoding using a scikit-learn Pipeline

4. **Baseline Modeling**

   * Logistic Regression
   * ROC-AUC evaluation
   * Precision, recall, F1-score, and confusion matrix
   * Classification threshold analysis

5. **Business Risk Analysis**

   * Interpretation of predicted default probability as PD
   * Probability calibration analysis
   * Introduction of PD, LGD, and EAD
   * Expected Loss framework:

   `Expected Loss = PD × LGD × EAD`

6. **Model Improvement and Comparison**

   * Baseline Logistic Regression
   * Weighted Logistic Regression
   * Random Forest
   * Business-oriented threshold adjustment

7. **Model Explainability and Risk Strategy**

   * Logistic Regression coefficient interpretation
   * Risk segmentation
   * Observed default rate validation
   * Lending strategy recommendations

---

## Model Comparison

### Classification Threshold Analysis

The baseline Logistic Regression model produces useful risk rankings, but the default classification threshold of `0.50` is too conservative for this imbalanced credit risk dataset.

Lowering the decision threshold substantially improves the model's ability to identify actual defaulters, while also increasing false positives. This illustrates the trade-off between **precision and recall** when selecting an operating threshold for credit risk decisions.

<p align="center">
  <img src="reports/figures/threshold_tradeoff.png" alt="Precision Recall Trade-off Across Classification Thresholds">
</p>

A threshold of `0.10` was selected as a practical operating point for the baseline Logistic Regression model because it provides a substantially higher recall while maintaining a reasonable precision-recall balance.

### Model Performance Comparison

Three modeling approaches were evaluated.

| Model                                           | ROC-AUC | Precision (Default) | Recall (Default) | F1-score |
| ----------------------------------------------- | ------: | ------------------: | ---------------: | -------: |
| Baseline Logistic Regression (threshold = 0.10) |  0.7493 |              0.1824 |           0.5829 |   0.2778 |
| Weighted Logistic Regression (threshold = 0.50) |  0.7491 |              0.1617 |           0.6765 |   0.2610 |
| Random Forest (threshold = 0.10)                |  0.7373 |              0.1752 |           0.5932 |   0.2705 |

ROC-AUC is threshold-independent, while precision, recall, and F1-score are reported using selected operating thresholds.

The **Baseline Logistic Regression** provides the strongest overall discrimination and achieves a relatively balanced precision-recall trade-off after threshold adjustment.

The **Weighted Logistic Regression** produces the highest recall, identifying approximately **67.7% of actual defaulters**. This makes it particularly useful for risk-screening scenarios where failing to identify a risky borrower may be more costly than generating additional false positives.

The **Random Forest** captures nonlinear relationships but does not outperform Logistic Regression in overall discrimination. Its predicted probabilities are also concentrated at relatively low levels, requiring substantial threshold adjustment.

Overall, the results support **Logistic Regression as the primary modeling framework** because of its combination of discrimination performance, interpretability, and suitability for probability-based credit risk analysis.

---

## Model Explainability

Logistic Regression coefficients were used to examine factors associated with higher and lower predicted default risk.

<p align="center">
  <img src="reports/figures/logistic_coefficients.png" alt="Logistic Regression Risk Factors">
</p>

Examples of factors associated with **higher predicted default risk** include:

* Unemployment
* Lower educational attainment
* Several higher-risk employment organization categories

Factors associated with **lower predicted default risk** include:

* Higher external credit scores
* Academic degree
* Pension income
* Several relatively stable employment categories

The coefficients represent **statistical associations rather than causal relationships**. Model outputs should therefore be interpreted together with business knowledge and appropriate credit policies.

---

## Risk Segmentation

Predicted default probabilities from the Baseline Logistic Regression model were used to divide customers into three risk groups:

* **Low Risk:** PD < 10%
* **Medium Risk:** 10% ≤ PD < 30%
* **High Risk:** PD ≥ 30%

The resulting portfolio segmentation was:

| Risk Segment | Customers | Observed Default Rate |
| ------------ | --------: | --------------------: |
| Low Risk     |    45,633 |                 4.54% |
| Medium Risk  |    14,372 |                16.22% |
| High Risk    |     1,498 |                37.58% |

<p align="center">
  <img src="reports/figures/risk_segmentation.png" alt="Observed Default Rate by Risk Segment">
</p>

Observed default rates increase substantially across the three groups.

The **High Risk** segment has an observed default rate of approximately **37.6%**, compared with only **4.5%** for the Low Risk group. This means that the high-risk group has a default rate more than eight times that of the low-risk group.

The results indicate that predicted probabilities provide meaningful separation between borrowers with different credit risk profiles.

---

## Business Recommendations

### Low-Risk Customers

These borrowers have the lowest observed default rate and can be considered relatively reliable customers.

Possible strategies include:

* Standard or accelerated loan approval
* Simplified additional checks where appropriate
* Higher credit limits for qualified borrowers

### Medium-Risk Customers

These borrowers show a moderate level of default risk and may require additional assessment before lending decisions.

Possible strategies include:

* Additional income and affordability verification
* Moderate initial credit limits
* Closer post-approval monitoring

### High-Risk Customers

These borrowers demonstrate substantially higher observed default rates and require stronger risk controls.

Possible strategies include:

* Manual review or rejection where risk exceeds policy limits
* Reduced loan exposure
* Additional guarantees or stricter lending conditions

This differentiated approach can help balance **credit loss control and business growth**, rather than applying the same decision rule to every applicant.

---

## Repository Structure

```text
Credit Risk Analytics/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── baseline_logistic.pkl
│   └── weighted_logistic.pkl
│
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_business_risk_analysis.ipynb
│   ├── 05_model_improvement.ipynb
│   └── 06_model_explainability_and_strategy.ipynb
│
├── reports/
│   └── figures/
│       ├── threshold_tradeoff.png
│       ├── logistic_coefficients.png
│       └── risk_segmentation.png
│
├── src/
├── README.md
├── requirements.txt
└── .gitignore
```

The notebooks preserve the complete analytical workflow:

* `notebooks/` contains the original analysis, model development, evaluation, and business interpretation.
* `src/` contains reusable Python components extracted from the analytical workflow.
* `reports/figures/` contains selected visual results used in the project documentation.
* `models/` contains saved trained model artifacts where practical.

The trained Random Forest artifact is not included in the repository because of its large file size and can be reproduced from the training workflow.

---

## Reproducing the Analysis

1. Download `application_train.csv` from the official Kaggle competition page.

2. Place the file at:

   ```text
   data/raw/application_train.csv
   ```

3. Install the project dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the notebooks in order:

   ```text
   01_data_audit.ipynb
   02_eda.ipynb
   03_feature_engineering.ipynb
   04_business_risk_analysis.ipynb
   05_model_improvement.ipynb
   06_model_explainability_and_strategy.ipynb
   ```

The notebooks preserve the full analytical reasoning from initial data inspection through model development and business strategy.

---

## Tools and Technologies

* Python 3.11.7
* pandas
* NumPy
* scikit-learn
* matplotlib
* Jupyter Notebook
* joblib

---

## Key Takeaways

Effective credit risk analytics requires more than maximizing predictive accuracy.

The main findings from this project are:

* Logistic Regression provides strong and interpretable credit risk discrimination.
* Class weighting substantially improves the detection of actual defaulters.
* Classification threshold selection has a major impact on operational risk performance.
* More complex nonlinear models do not necessarily provide better results for every credit risk dataset.
* Predicted default probabilities can be translated into meaningful portfolio risk segments.
* Risk segmentation can support differentiated lending and risk-management strategies.

The final modeling approach therefore prioritizes **interpretability, probability-based risk assessment, and business usability alongside predictive performance**.
