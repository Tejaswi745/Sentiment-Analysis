import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("imdb dataset.csv")

# Features and target
X = df["review"]
y = df["sentiment"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=10000
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train model
print("Training model...")

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel trained successfully!")
print(f"Accuracy: {accuracy:.2%}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

import joblib

# Save trained model
joblib.dump(model, "sentiment_model.pkl")

print("\nModel saved successfully as sentiment_model.pkl")
# Test predictions
test_reviews = [
    "This movie was absolutely amazing and I loved it",
    "This movie was boring and a complete waste of time",
    "The movie was okay, nothing special"
]

predictions = model.predict(test_reviews)

print("\nTest Predictions:")

for review, prediction in zip(test_reviews, predictions):
    print(f"\nReview: {review}")
    print(f"Predicted Sentiment: {prediction}")