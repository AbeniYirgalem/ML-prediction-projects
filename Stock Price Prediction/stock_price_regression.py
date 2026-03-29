from pathlib import Path
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np


def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    df["date_ordinal"] = df["date"].map(pd.Timestamp.toordinal)

    # Use current-day prices as features to predict next-day Stock_1 price.
    df["target_next_stock_1"] = df["Stock_1"].shift(-1)
    df = df.dropna().reset_index(drop=True)
    df = df.drop(columns=["date"])
    return df


def train_and_evaluate(df: pd.DataFrame) -> None:
    X = df.drop(columns=["target_next_stock_1"])
    y = df["target_next_stock_1"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # Older sklearn versions lack squared=False; compute RMSE manually.
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_pred)

    print("Linear Regression for Next-Day Stock_1 Prediction")
    print(f"Samples: train={len(X_train)}, test={len(X_test)}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R^2: {r2:.3f}")

    sample_features = X_test.iloc[:5]
    sample_predictions = model.predict(sample_features)
    print("\nSample predictions (first 5 rows of test set):")
    preview = sample_features.copy()
    preview["predicted_next_stock_1"] = np.round(sample_predictions, 4)
    print(preview)


def main() -> None:
    csv_path = Path(__file__).resolve().parent / "stock_data.csv"
    df = load_data(csv_path)
    train_and_evaluate(df)


if __name__ == "__main__":
    main()
