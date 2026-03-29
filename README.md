# Group-3 Projects (Machine Learning)

This repository contains four beginner-friendly machine learning projects implemented in Python:

- Demand Forecasting (Linear Regression)
- Email Spam Detection (Decision Tree + TF-IDF)
- House Price Prediction (Linear Regression)
- Stock Price Prediction (Linear Regression)

## Project Structure

- `Demand Forecasting/`
  - `demand_forecasting_lr.py`
  - `demand_forecasting_dataset (1).csv`
- `Email Spam Detection/`
  - `spam_detection_decision_tree.py`
  - `spam.csv`
- `House Price Prediction/`
  - `house_price_regression.py`
  - `house prediction data.csv`
- `Stock Price Prediction/`
  - `stock_price_regression.py`
  - `stock_data.csv`

## Requirements

- Python 3.9+
- pip

Python packages used:

- pandas
- scikit-learn
- numpy
- matplotlib (optional, used for spam model visualizations)

Install dependencies:

```powershell
pip install pandas scikit-learn numpy matplotlib
```

## How To Run

Open a terminal in this workspace root and run one script at a time.

### 1) Demand Forecasting

```powershell
python ".\Demand Forecasting\demand_forecasting_lr.py"
```

What it does:

- Loads demand data from CSV
- Converts date to ordinal numeric feature
- Trains Linear Regression
- Prints RMSE, R^2, and sample predictions

### 2) Email Spam Detection

```powershell
python ".\Email Spam Detection\spam_detection_decision_tree.py"
```

What it does:

- Loads and cleans spam/ham text messages
- Creates TF-IDF features
- Trains a Decision Tree classifier
- Prints accuracy, precision, recall, F1-score, confusion matrix
- Optionally shows confusion matrix/tree plots (if matplotlib is installed)
- Supports custom message prediction in an interactive loop

### 3) House Price Prediction

```powershell
python ".\House Price Prediction\house_price_regression.py"
```

What it does:

- Loads house data from CSV
- Converts date and drops non-numeric/location columns
- Trains Linear Regression to predict price
- Prints RMSE, R^2, and sample predictions

### 4) Stock Price Prediction

```powershell
python ".\Stock Price Prediction\stock_price_regression.py"
```

What it does:

- Loads stock data from CSV
- Converts date to ordinal feature
- Creates next-day target for `Stock_1`
- Trains Linear Regression
- Prints RMSE, R^2, and sample predictions

## Notes

- Keep each CSV file in the same folder as its corresponding script.
- If a script cannot find a dataset, verify file names and folder locations.
- For best reproducibility, use a virtual environment.
