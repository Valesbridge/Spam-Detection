# SMS Spam Detection

This project trains a binary classifier to predict whether an SMS message is spam or not spam.

## Approach
- Load the `spam.csv` dataset
- Use `TfidfVectorizer` to transform SMS text into numeric features
- Train a `LogisticRegression` model
- Evaluate with accuracy, classification report, and confusion matrix

## Files
- `spam_classification.py`: main training and evaluation script
- `requirements.txt`: Python dependencies

## Usage
1. Place `spam.csv` in the same folder as `spam_classification.py`.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the script:

```bash
python spam_classification.py
```
