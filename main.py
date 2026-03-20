import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

dfTrain = pd.read_csv("log-regression-loan-approval-ml/train_u6lujuX_CVtuZ9i.csv")
dfTest = pd.read_csv("log-regression-loan-approval-ml/test_Y3wMUE5_7gLdaTN.csv")

"""print("Training Data")
print(dfTrain.head())
print(" ")
print("Testing Data")
print(dfTest.head())"""

# print(dfTrain.info)
# print(dfTrain.describe)

"""heatmap = sns.heatmap(dfTest.isnull())
# print(heatmap)
plt.title("Missing Value - Test Data")
plt.show()"""

#1. DATA CLEANING
#FILLING MISSING VALUES
#A. categorical data - fill with mode
for col in ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Credit_History', 'Loan_Amount_Term']:
    dfTrain[col] = dfTrain[col].fillna(dfTrain[col].mode()[0])
    dfTest[col]  = dfTest[col].fillna(dfTest[col].mode()[0])

#B. numerical data - fill with median (robust to OUTLIERS)
dfTrain['LoanAmount'] = dfTrain['LoanAmount'].fillna(dfTrain['LoanAmount'].median())
dfTest['LoanAmount']  = dfTest['LoanAmount'].fillna(dfTest['LoanAmount'].median())

print("Missing values remaining:", dfTrain.isnull().sum().sum())  #should be 0

#2. EDA - EXPLORATORY DATA ANALYSIS
#understand patterns
#A. Loan approval rate
plt.figure()
LoanApprovalRate = dfTrain['Loan_Status'].value_counts().plot(kind='bar', color=['salmon', 'steelblue'])
LoanApprovalRate.set_title("Loan Approval Distribution")
LoanApprovalRate.set_xticklabels(['Approved', 'Rejected'], rotation=0)
#LOGISTIC REGRESSION : TAKE APPROVED - CLASS 1 AND REJECTED - CLASS 2

#B. Credit history vs Loan status (most important feature)
# plt.figure()
creditHistory = pd.crosstab(dfTrain['Credit_History'], dfTrain['Loan_Status']).plot(kind='bar')
creditHistory.set_title("Credit History vs Loan Status")
creditHistory.set_xticklabels(['Bad Credit', 'Good Credit'], rotation=0)

#C. Income distribution
plt.figure()
incomeDistribution = dfTrain['ApplicantIncome'].plot(kind='hist', bins=40, title="Applicant Income Distribution")
plt.xticks(rotation=0)
plt.xlabel("Income")

plt.show()
#single show() at the end opens ALL FIGURES at once

#3. DATA PREPROCESSING
# Encode Categorical Columns
# Convert text columns to numbers (ML requires numbers)
le = LabelEncoder()

# Columns to encode
cat_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']

for col in cat_cols:
    dfTrain[col] = le.fit_transform(dfTrain[col])
    dfTest[col]  = le.fit_transform(dfTest[col])

# Encode target
dfTrain['Loan_Status'] = le.fit_transform(dfTrain['Loan_Status'])  # Y=1, N=0

# Drop Loan_ID (not useful for prediction)
X = dfTrain.drop(['Loan_ID', 'Loan_Status'], axis=1)
y = dfTrain['Loan_Status']

"""1. Label Encoding — categorical columns get converted to numbers:
Original                                         Encoded
-------------------------------------------------------------
Gender: Male / Female                            1 / 0
Married: Yes / No                                1 / 0
Dependents: 0, 1, 2, 3+                          0, 1, 2, 3
Education: Graduate / Not Graduate               0 / 1
Self_Employed: Yes / No                          1 / 0
Property_Area: Rural / Semiurban / Urban         0 / 1 / 2

2. Target encoding:
Original                                         Encoded
-------------------------------------------------------------
Loan_Status: Y / N                               1 / 0"""

#4. TRAIN / VALIDATE SPLIT AND MODEL TRAINING
# SPLIT - DIVIDE INTO TRAINING AND TESTING DATA COZ IF BOTH ARE SAME DATASETS - MODEL WOULD MEMORIZE AND GET 100% SCORE, 
# 2 STAGES COMBINED
# Hold back 20% of training data to honestly evaluate the model
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_val)
print("Accuracy:", accuracy_score(y_val, y_pred))
print(classification_report(y_val, y_pred))

"""Metric              What it means
------------------------------------------------------------------------------
Precision              Of all predicted approved, how many were actually approved?
Recall                 Of all actual approved, how many did we catch?
F1-score               Balance between precision and recall
Support                How many actual samples in that class"""

"""EXAMPLE RUN
ACCURACY - 78% APPROX
Class 0 (Rejected) — precision 95% but recall only 42% → model misses a lot of rejections, labelling them as approved

Class 1 (Approved) — recall 99% → model almost always catches approvals
This is because your data is imbalanced (422 approved vs 192 rejected)"""

#5. CONFUSION MATRIX
cm = confusion_matrix(y_val, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Rejected', 'Approved'],
            yticklabels=['Rejected', 'Approved'])
plt.title("Confusion Matrix")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.show()

#6. PREDICT ON TEST DATA
X_test = dfTest.drop(['Loan_ID'], axis=1)
dfTest['Loan_Status_Predicted'] = model.predict(X_test)
dfTest['Loan_Status_Predicted'] = dfTest['Loan_Status_Predicted'].map({1: 'Y', 0: 'N'})

print(dfTest[['Loan_ID', 'Loan_Status_Predicted']].head(10))
dfTest[['Loan_ID', 'Loan_Status_Predicted']].to_csv("predictions.csv", index=False)
