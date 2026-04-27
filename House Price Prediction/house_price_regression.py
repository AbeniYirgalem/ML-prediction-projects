from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # Convert date to numeric format
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d %H:%M:%S")
    df["date_ordinal"] = df["date"].map(pd.Timestamp.toordinal)

    # Drop non-useful or non-numeric columns
    df = df.drop(columns=["date", "street", "city", "statezip", "country"])

    return df

# split data, train model, evaluate performance
def train_and_evaluate(df: pd.DataFrame) -> LinearRegression:
    # Separate features and target variable
    X = df.drop(columns=["price"])
    y = df["price"]

    # Split into training and test data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}\n")

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Evaluate on test data
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("Model Performance on Test Data:")
    print(f"RMSE: {rmse:,.0f}")
    print(f"R² Score: {r2:.3f}\n")

    return model, X_train.columns


def predict_custom_sample(model, feature_columns):
    # Your custom house input
    sample_data = {
        "bedrooms": 3,
        "bathrooms": 2,
        "sqft_living": 1800,
        "sqft_lot": 5000,
        "floors": 1,
        "waterfront": 0,
        "view": 0,
        "condition": 3,
        "sqft_above": 1500,
        "sqft_basement": 300,
        "yr_built": 2005,
        "yr_renovated": 0,
        "date_ordinal": pd.Timestamp("2024-01-01").toordinal()
    }

    sample_df = pd.DataFrame([sample_data])

    # Ensure same feature order as training
    sample_df = sample_df.reindex(columns=feature_columns, fill_value=0)

    prediction = model.predict(sample_df)

    print("🏠 Custom House Prediction:")
    print(sample_df)
    print(f"\nPredicted Price: {prediction[0]:,.0f}")


def main():
    csv_path = Path(__file__).resolve().parent / "house prediction data.csv"

    # Load dataset
    df = load_data(csv_path)

    # Train model + evaluate
    model, feature_columns = train_and_evaluate(df)

    # Predict custom sample
    predict_custom_sample(model, feature_columns)


if __name__ == "__main__":
    main()