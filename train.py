from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

# Sample training data
texts = [
    "python developer with machine learning experience",
    "experienced data scientist with deep learning",
    "frontend developer with react js",
    "sales and marketing executive",
]

labels = [1, 1, 0, 0]  # 1 = technical, 0 = non-technical

# ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression())
])

# Train
model.fit(texts, labels)

# Save model
joblib.dump(model, "app/model.pkl")

print("model.pkl created successfully")
