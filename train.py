
import pandas as pd
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_csv("set4_delivery_status.csv")
df = df.drop_duplicates()

X = df.drop("delivery_status", axis=1)

y = df["delivery_status"].str.strip().str.lower().map({
    "on_time": 0,
    "delayed": 1
})

if y.isnull().any():
    raise ValueError("Invalid target values")

cat_cols = X.select_dtypes(include="object").columns
num_cols = X.select_dtypes(exclude="object").columns

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_cols)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

model.fit(X_train, y_train)

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)
f1 = f1_score(y_test, pred, zero_division=0)

if accuracy < 0.50:
    raise ValueError("Model accuracy is below threshold")

joblib.dump(model, "delivery_model.pkl")

with open("metrics.json", "w") as f:
    json.dump({
        "accuracy": accuracy,
        "f1_score": f1
    }, f, indent=4)

print("Training completed")
print("Accuracy:", accuracy)
print("F1 Score:", f1)
