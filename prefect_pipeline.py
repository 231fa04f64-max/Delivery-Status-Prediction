
import pandas as pd

from prefect import task, flow

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

@task
def load_data():
    df = pd.read_csv("set4_delivery_status.csv")
    df = df.drop_duplicates()
    return df

@task
def preprocess_data(df):

    X = df.drop("delivery_status", axis=1)

    y = df["delivery_status"].str.strip().str.lower().map({
        "on_time": 0,
        "delayed": 1
    })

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

    return preprocessor, X_train, X_test, y_train, y_test

@task
def train_model(data):

    preprocessor, X_train, X_test, y_train, y_test = data

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(random_state=42))
    ])

    model.fit(X_train, y_train)

    return model, X_test, y_test

@task
def evaluate_model(data):

    model, X_test, y_test = data

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Model Accuracy:", accuracy)

    return accuracy

@flow(name="Delivery-Prediction-Pipeline")
def delivery_pipeline():

    df = load_data()

    processed_data = preprocess_data(df)

    trained_model = train_model(processed_data)

    evaluate_model(trained_model)

if __name__ == "__main__":
    delivery_pipeline()
