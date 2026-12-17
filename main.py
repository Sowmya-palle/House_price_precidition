
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data(1).csv"
MODEL_PATH = BASE_DIR / "house_price_model.joblib"

numeric_features = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot",
    "floors", "waterfront", "view", "condition",
    "sqft_above", "sqft_basement", "yr_built", "yr_renovated"
]

categorical_features = ["city", "statezip"]
target = "price"


def train_model():

    df = pd.read_csv("data (1).csv")

    features = numeric_features + categorical_features

    df = df.dropna(subset=[target])
    df = df[df[target] > 0]

    X = df[features]
    y = df[target]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocess = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    model = Pipeline([
        ("preprocess", preprocess),
        ("regression", LinearRegression())
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5

    metrics = {
        "r2": float(r2),
        "mae": float(mae),
        "rmse": float(rmse),
        "rows_used": len(df)
    }

    joblib.dump(model, MODEL_PATH)

    print("Model Training Completed")
    print("R2 Score:", r2)
    print("MAE:", mae)
    print("RMSE:", rmse)

    return model, metrics


if __name__ == "__main__":
    train_model()
