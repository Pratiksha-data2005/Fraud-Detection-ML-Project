# Fraud Detection ML Project

## 1. Project Overview
This project focuses on detecting fraudulent financial transactions using Machine Learning.

The main objective is to identify potentially fraudulent transactions based on transaction details and build a classification model to distinguish between legitimate and fraudulent transactions.

## 2. Dataset
- **Dataset:** Fraud Detection Dataset
- **Source:** [Kaggle – Fraud Detection Dataset](https://www.kaggle.com/datasets/ranjitmandal/fraud-detection-dataset-csv)
- **Total Records:** 50,119
- **Target Variable:** `Fraudulent`
  - 0 – Legitimate Transaction
  - 1 – Fraudulent Transaction

## 3. Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- MySQL
- Streamlit
- Joblib

## 4. Project Workflow

### Data Cleaning
- Handled missing values.
- Removed exact duplicate records.
- Checked data types and inconsistencies.
- Prepared the dataset for analysis.

### Exploratory Data Analysis (EDA)
- Analyzed fraud and non-fraud transactions.
- Studied transaction amount distribution.
- Analyzed transaction types, devices and payment methods.
- Identified patterns and insights related to fraudulent transactions.

### Machine Learning
- Performed feature encoding and scaling.
- Split data into training and testing sets.
- Trained and evaluated classification algorithms.
- Compared model performance using confusion matrix, precision, recall and F1-score.

## 5. Final Model
**Random Forest Classifier**

The Random Forest model was selected as the final model.

- Algorithm: Random Forest Classifier
- Number of Estimators: 200
- Maximum Depth: 15
- Class Weight: Balanced
- Decision Threshold: 0.30

## 6. Project Structure

```text
Fraud-Detection-ML-Project/
│
├── EDA/
│   ├── 01_Data_Cleaning.ipynb
│   └── 02_EDA.ipynb
│
├── ML_Modeling/
│   └── 03_Fraud_Detection_ML_Modeling.ipynb
│
├── Deployment/
│   ├── app.py
│   ├── fraud_detection_model.pkl
│   ├── fraud_threshold.pkl
│   ├── fraud_encoder.pkl
│   ├── fraud_scaler.pkl
│   ├── categorical_features.pkl
│   └── numerical_features.pkl
│
└── requirements.txt
```

## 7. Key Learnings
- Data cleaning and preprocessing.
- Exploratory Data Analysis.
- Handling imbalanced classification data.
- Feature encoding and scaling.
- Random Forest classification.
- Model evaluation using confusion matrix and classification metrics.
- Saving and preparing a trained model for deployment.

## 8. Future Scope
- Improve fraud detection performance.
- Explore additional feature engineering techniques.
- Deploy the model using Streamlit.

## 9. Author
**Pratiksha**

Aspiring Data Analyst | Data Science Enthusiast
