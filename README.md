# Loan Prediction using Machine Learning

## Project Overview

This project predicts whether a loan application will be approved or rejected based on applicant information such as income, education, loan amount, credit history, and other factors. The project demonstrates the use of Machine Learning classification techniques for loan approval prediction and credit risk assessment.

## Objective

To build a Machine Learning model that can predict loan approval status using historical loan application data.

## Dataset

The project uses the Loan Prediction Dataset containing 614 records and 13 attributes including:

* Gender
* Married
* Dependents
* Education
* Self_Employed
* ApplicantIncome
* CoapplicantIncome
* LoanAmount
* Loan_Amount_Term
* Credit_History
* Property_Area
* Loan_Status

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib

## Data Preprocessing

The following preprocessing steps were performed:

1. Handling missing values using Mode and Median.
2. Label Encoding for categorical features.
3. Feature and target separation.
4. Train-Test Split (80% Training, 20% Testing).

## Machine Learning Algorithm

Logistic Regression

## Model Evaluation

Results obtained:

* Accuracy: 78.86%
* Precision: 75.96%
* Recall: 98.75%
* F1 Score: 85.87%

Confusion Matrix:

[[18, 25],
[1, 79]]

## Project Structure

CodeAlpha_LoanPrediction/

├── data/

│   ├── train.csv

│   └── test.csv

├── credit_scoring.py

├── loan_prediction_model.pkl

├── requirements.txt

└── README.md

## How to Run

1. Install required libraries:

pip install -r requirements.txt

2. Run the project:

python3 credit_scoring.py

## Conclusion

The Logistic Regression model successfully predicts loan approval status with good performance. The project demonstrates data preprocessing, feature engineering, model training, prediction, and evaluation using Machine Learning techniques.

## Author

Vishwasri Pulkanti

CodeAlpha Machine Learning Internship Project

