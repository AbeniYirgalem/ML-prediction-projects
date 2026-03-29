"""
Email/SMS Spam Detection using Decision Tree Classifier.

This script performs the full machine learning workflow:
1) Load dataset (spam.csv) with pandas
2) Preprocess text (lowercase, punctuation removal, tokenization, stopword removal)
3) Convert text into TF-IDF features
4) Split into train/test sets
5) Train DecisionTreeClassifier
6) Evaluate model (accuracy, precision, recall, F1-score, confusion matrix)
7) Predict custom messages
"""

from __future__ import annotations

import re
import string
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier


# -----------------------------
# Configuration
# -----------------------------
DATA_FILE = "spam.csv"
TEST_SIZE = 0.2
RANDOM_STATE = 42
MAX_FEATURES = 5000


# -----------------------------
# Data Loading and Preparation
# -----------------------------
def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load and normalize dataset columns to: label, message."""
    df = pd.read_csv(csv_path, encoding="latin-1")

    # Keep only the first 2 columns (common format: v1, v2, plus possible extra empty columns)
    df = df.iloc[:, :2].copy()
    df.columns = ["label", "message"]

    # Remove rows where message/label is missing
    df.dropna(subset=["label", "message"], inplace=True)

    # Convert labels: spam -> 1, ham -> 0
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    df.dropna(subset=["label"], inplace=True)
    df["label"] = df["label"].astype(int)

    return df


# -----------------------------
# Text Preprocessing
# -----------------------------
def clean_text(text: str, stop_words: set[str]) -> str:
    """
    Clean text by:
    - lowercase conversion
    - punctuation removal
    - tokenization
    - stopword removal
    Returns cleaned text joined back as a single string.
    """
    # 1) Lowercase
    text = text.lower()

    # 2) Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # 3) Tokenize (extract alphabetic words)
    tokens = re.findall(r"[a-z]+", text)

    # 4) Remove stopwords
    filtered_tokens = [token for token in tokens if token not in stop_words]

    return " ".join(filtered_tokens)


def preprocess_messages(messages: Iterable[str]) -> list[str]:
    """Apply cleaning to all messages."""
    stop_words = set(ENGLISH_STOP_WORDS)
    return [clean_text(str(message), stop_words) for message in messages]


# -----------------------------
# Feature Extraction
# -----------------------------
def build_tfidf_features(messages: list[str]) -> tuple[TfidfVectorizer, object]:
    """Convert cleaned text to TF-IDF feature matrix."""
    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES)
    X = vectorizer.fit_transform(messages)
    return vectorizer, X


# -----------------------------
# Modeling and Evaluation
# -----------------------------
def evaluate_model(y_true: pd.Series, y_pred: list[int], model_name: str) -> None:
    """Print standard classification metrics and confusion matrix values."""
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print(f"\n===== {model_name} Evaluation =====")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print(cm)


def plot_confusion_matrix(y_true: pd.Series, y_pred: list[int]) -> None:
    """Display confusion matrix plot if matplotlib is available."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib is not installed. Skipping confusion matrix plot.")
        return

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=["Ham (0)", "Spam (1)"],
        cmap="Blues",
    )
    plt.title("Decision Tree - Confusion Matrix")
    plt.tight_layout()
    plt.show()


def visualize_tree(
    model: DecisionTreeClassifier, vectorizer: TfidfVectorizer, max_depth: int = 3
) -> None:
    """Optional: visualize the top levels of the decision tree."""
    try:
        import matplotlib.pyplot as plt
        from sklearn.tree import plot_tree
    except ImportError:
        print("\nmatplotlib is not installed. Skipping decision tree visualization.")
        return

    plt.figure(figsize=(20, 10))
    plot_tree(
        model,
        feature_names=vectorizer.get_feature_names_out(),
        class_names=["Ham", "Spam"],
        filled=True,
        max_depth=max_depth,
        fontsize=8,
    )
    plt.title(f"Decision Tree (Top {max_depth} Levels)")
    plt.tight_layout()
    plt.show()


def predict_custom_message(
    message: str,
    model: DecisionTreeClassifier,
    vectorizer: TfidfVectorizer,
) -> None:
    """Predict whether a custom message is spam or not spam."""
    cleaned = preprocess_messages([message])
    features = vectorizer.transform(cleaned)
    prediction = model.predict(features)[0]

    label = "Spam" if prediction == 1 else "Not Spam"
    print(f"\nCustom Message: {message}")
    print(f"Prediction: {label}")


def compare_with_naive_bayes(
    X_train,
    X_test,
    y_train: pd.Series,
    y_test: pd.Series,
) -> None:
    """Bonus: train and evaluate a Multinomial Naive Bayes model."""
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)
    nb_predictions = nb_model.predict(X_test)

    evaluate_model(y_test, nb_predictions, "Multinomial Naive Bayes")


# -----------------------------
# Main Execution
# -----------------------------
def main() -> None:
    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / DATA_FILE

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at: {data_path}\n"
            "Please place spam.csv in the same folder as this script."
        )

    print("Loading dataset...")
    df = load_dataset(data_path)
    print(f"Dataset loaded successfully. Rows: {len(df)}")

    print("\nPreprocessing text...")
    cleaned_messages = preprocess_messages(df["message"])

    print("Creating TF-IDF features...")
    vectorizer, X = build_tfidf_features(cleaned_messages)
    y = df["label"]

    print("Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("Training Decision Tree model...")
    decision_tree = DecisionTreeClassifier(random_state=RANDOM_STATE)
    decision_tree.fit(X_train, y_train)

    print("Evaluating Decision Tree model...")
    dt_predictions = decision_tree.predict(X_test)
    evaluate_model(y_test, dt_predictions, "Decision Tree Classifier")

    # Display confusion matrix as a plot (if matplotlib is available)
    plot_confusion_matrix(y_test, dt_predictions)

    # Bonus: compare with Naive Bayes
    print("\nBonus: Comparing with Naive Bayes...")
    compare_with_naive_bayes(X_train, X_test, y_train, y_test)

    # Bonus: visualize decision tree (top levels only)
    print("\nBonus: Visualizing the decision tree (top levels)...")
    visualize_tree(decision_tree, vectorizer, max_depth=3)

    # Custom prediction example required by prompt
    sample_message = "Congratulations! You won a free ticket"
    predict_custom_message(sample_message, decision_tree, vectorizer)

    # Optional interactive prediction loop for users
    print("\nTry your own messages. Press Enter on an empty line to stop.")
    while True:
        user_input = input("Enter a message: ").strip()
        if user_input == "":
            print("Exiting custom prediction mode.")
            break
        predict_custom_message(user_input, decision_tree, vectorizer)


if __name__ == "__main__":
    main()
