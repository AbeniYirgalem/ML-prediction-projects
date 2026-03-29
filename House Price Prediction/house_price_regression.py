from pathlib import Path
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np


def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d %H:%M:%S")
    df["date_ordinal"] = df["date"].map(pd.Timestamp.toordinal)
    df = df.drop(columns=["date", "street", "city", "statezip", "country"])
    return df


def train_and_evaluate(df: pd.DataFrame) -> None:
    X = df.drop(columns=["price"])
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # Compute RMSE manually to support older sklearn versions.
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_pred)

    print("Linear Regression for House Price Prediction")
    print(f"Samples: train={len(X_train)}, test={len(X_test)}")
    print(f"RMSE: {rmse:,.0f}")
    print(f"R^2: {r2:.3f}")

    sample_features = X_test.iloc[:5]
    sample_predictions = model.predict(sample_features)
    print("\nSample predictions (first 5 rows of test set):")
    preview = sample_features.copy()
    preview["predicted_price"] = np.round(sample_predictions, 0)
    print(preview)


def main() -> None:
    csv_path = Path(__file__).resolve().parent / "house prediction data.csv"
    df = load_data(csv_path)
    train_and_evaluate(df)


if __name__ == "__main__":
    main()
