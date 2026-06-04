import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def load_dataset(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset file not found: {csv_path}. Please place 'spam.csv' in this folder."
        )

    df = pd.read_csv(csv_path, encoding="latin-1")
    if "v1" in df.columns and "v2" in df.columns:
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
    elif "label" in df.columns and "message" in df.columns:
        df = df[["label", "message"]]
    else:
        raise ValueError(
            "Unexpected CSV format. Expected columns 'v1'/'v2' or 'label'/'message'."
        )

    df = df.dropna(subset=["label", "message"])
    return df


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(stop_words="english", lowercase=True, max_df=0.9)),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )


def train_and_evaluate(df: pd.DataFrame):
    X = df["message"].astype(str)
    y = df["label"].map({"ham": 0, "spam": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("Evaluation results:\n")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return model


def predict_message(model: Pipeline, text: str) -> str:
    label = model.predict([text])[0]
    return "spam" if label == 1 else "ham"


def main():
    csv_path = os.path.join(os.path.dirname(__file__), "spam.csv")
    df = load_dataset(csv_path)
    model = train_and_evaluate(df)

    examples = [
        "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question(std txt rate)",
        "Hey nice to hear from you. I will call you later tonight.",
    ]

    print("\nSample predictions:")
    for text in examples:
        prediction = predict_message(model, text)
        print(f"- {prediction.upper()}: {text}")


if __name__ == "__main__":
    main()
