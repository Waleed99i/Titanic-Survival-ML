# Machine Learning Project - Titanic Survival Prediction


This project investigates passenger survival prediction on the famous **Titanic dataset** using a combination of exploratory data analysis, feature engineering, preprocessing pipelines, and multiple machine learning models.

---

# Dataset

The project uses the **Titanic Survival Dataset**, containing information about **891 passengers** aboard the RMS Titanic and whether they survived the disaster.

Features include:

* Passenger Class (`Pclass`)
* Gender (`Sex`)
* Age
* Fare
* Number of Siblings/Spouses (`SibSp`)
* Number of Parents/Children (`Parch`)
* Embarkation Port (`Embarked`)
* Cabin Information
* Ticket Information

Target Variable:

```text
Survived
0 -> Did not survive
1 -> Survived
```

---

# Project Overview

The project was divided into multiple phases:

* Exploratory Data Analysis (EDA)
* Statistical Analysis
* Feature Engineering
* Data Preprocessing
* Model Training
* Model Evaluation
* Performance Comparison

The dataset was split using an **80-20 stratified split** to preserve the original class distribution.

---

# Models Implemented

## 1. Logistic Regression (Baseline Model)

A simple and interpretable linear model used as the project baseline.

### Performance

| Metric    | Value  |
| --------- | ------ |
| Accuracy  | 80.45% |
| Precision | 75.76% |
| Recall    | 72.46% |
| F1 Score  | 74.07% |

---

## 2. Random Forest (Main Model)

The primary model selected for the project due to its ability to capture nonlinear relationships and feature interactions.

### Performance

| Metric      | Value      |
| ----------- | ---------- |
| Accuracy    | **82.68%** |
| Precision   | **86.54%** |
| Recall      | 65.22%     |
| Specificity | 93.64%     |
| F1 Score    | **74.38%** |

This model achieved the **best overall performance** among all evaluated models.

---

## 3. Gradient Boosting (Flexible Comparison)

A boosting-based ensemble model used to compare against Random Forest.

### Performance

| Metric            | Value    |
| ----------------- | -------- |
| Accuracy          | 81.01%   |
| ROC-AUC           | **0.83** |
| Weighted F1 Score | 0.81     |

---

## Model Comparison

<p align="center">
  <img src="doc/comparison.png" alt="Model Comparison" width="800">
</p>

<p align="center">
  <em>Figure: Comparison of Logistic Regression, Random Forest, and Gradient Boosting performance metrics on the Titanic dataset.</em>
</p>

---

# Key Findings

* **Gender** was the strongest predictor of survival.
* **Passenger class** showed strong correlation with survival probability.
* Strong interaction effects existed between **Sex** and **Passenger Class**.
* Tree-based models slightly outperformed linear models.
* Increasing model complexity beyond moderate ensemble methods provided limited benefit due to dataset size.



---

# Setup and Installation

## 1. Clone the Repository

```bash
git clone git@github.com:Waleed99i/Titanic-Survival-ML.git 
cd Titanic-Survival-ML
```

---

## 2. Create Virtual Environment

### Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

### Windows

```powershell
python -m venv venv
venv\Scripts\activate
```

### macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3. Install Required Dependencies

```bash
pip install -r requirements.txt
```


---

# Deactivate Virtual Environment

```bash
deactivate
```

---

# Requirements

* Python 3.10 or above
* pip
* Virtual Environment (venv)

---

# Required Libraries

* pandas
* numpy
* matplotlib
* seaborn
* scikit-learn

---

# Notes

* Make sure Python is added to PATH.
* Install all dependencies before running the project.
* Activate the virtual environment before running the project.
* Results may vary slightly depending on the random seed and train-test split.

---

## Report

 **Detailed project report:** [Click here to read the full report](report/Phase_3.pdf)

---

# Contributors
This project is a part of the Complex Engineering Problem (CEP) done by following 2 students of UET Lahore :

| Name | GitHub | 
|----------|--------|
| Muhammad Waleed Akram | [@Waleed99i](https://github.com/Waleed99i) | 
| Abdul Muiz | [@abdmz162](https://github.com/abdmz162) | `abdmz` | 


# Final Conclusion

The project demonstrates that **careful exploratory data analysis and feature understanding are often more valuable than simply increasing model complexity**. Despite the use of ensemble methods, a simple Logistic Regression model achieved performance close to more sophisticated approaches, highlighting the importance of strong features in structured tabular datasets.

The **Random Forest classifier** achieved the best overall performance with an accuracy of **82.68%**, while **Gradient Boosting** provided the strongest ranking capability with a ROC-AUC score of **0.83**.
