import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
df = pd.read_csv("IRIS.csv")
print("Dataset Loaded Successfully!")
print(df.head())
if 'Id' in df.columns:
    df.drop('Id', axis=1, inplace=True)
df.columns = df.columns.str.lower()
X = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
y = df['species']
encoder = LabelEncoder()
y = encoder.fit_transform(y)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)
print("\nModel training completed!")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=encoder.classes_))
new_flower = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=['sepal_length', 'sepal_width', 'petal_length', 'petal_width'])
prediction = model.predict(new_flower)
print("\nPredicted Species:", encoder.inverse_transform(prediction)[0])
