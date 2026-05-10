!pip install -q kagglehub

import kagglehub
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

path = kagglehub.dataset_download(
    "uciml/pima-indians-diabetes-database"
)

print("Dataset downloaded successfully")
print("Dataset Path :", path)

df = pd.read_csv(path + "/diabetes.csv")

print("\nFirst 5 Rows of Dataset\n")
print(df.head())

print("\nDataset Information\n")
print(df.info())

print("\nChecking Missing Values\n")
print(df.isnull().sum())

print("\nStatistical Summary\n")
print(df.describe())

plt.figure(figsize=(6,5))

df['Outcome'].value_counts().plot(
    kind='bar'
)

plt.title("Diabetes Count")
plt.xlabel("Outcome")
plt.ylabel("Count")

plt.xticks(
    [0,1],
    ['Non-Diabetic','Diabetic'],
    rotation=0
)

plt.show()

plt.figure(figsize=(6,5))

plt.hist(df['Age'], bins=10)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")

plt.show()

plt.figure(figsize=(6,5))

plt.scatter(
    df['Glucose'],
    df['Outcome']
)

plt.title("Glucose vs Diabetes")
plt.xlabel("Glucose Level")
plt.ylabel("Outcome")

plt.show()

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("\nModel Training Completed Successfully")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy :")
print(round(accuracy * 100, 2), "%")

print("\nClassification Report\n")

print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix\n")
print(cm)

sample_data = [[2, 120, 70, 20, 79, 25.0, 0.5, 33]]

prediction = model.predict(sample_data)

print("\nCustom Prediction Result\n")

if prediction[0] == 1:
    print("The person is likely Diabetic")
else:
    print("The person is likely Non-Diabetic")
