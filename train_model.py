import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

from sklearn.model_selection import train_test_split

from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

# Load Dataset
data = pd.read_csv(
    "dataset/Resume.csv"
)

# Features and Labels
X = data["Resume_str"]
y = data["Category"]

# Convert Labels to Numbers
encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words="english")

X_vectorized = vectorizer.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y_encoded,
    test_size=0.2,
    random_state=42
)

# Train Model 
model = LinearSVC()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)
# Save Model
joblib.dump(model, "model.pkl")

# Save Vectorizer
joblib.dump(vectorizer, "vectorizer.pkl")

# Save Encoder
joblib.dump(encoder, "encoder.pkl")

print("Model Saved Successfully")