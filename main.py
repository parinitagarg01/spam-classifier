import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

print("Loading dataset...")

# Load dataset properly
data = pd.read_csv("spam.csv", sep='\t')

# Rename columns if needed
data.columns = ["label", "message"]

# Convert labels
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

print("Preparing data...")

# Convert text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(data['message'])
y = data['label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

print("Training model...")

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Check accuracy
predictions = model.predict(X_test)
acc = accuracy_score(y_test, predictions)

print("Model Accuracy:", acc)

print("\nReady to test messages!")

# User input
while True:
    msg = input("\nEnter a message (or type exit): ")
    if msg.lower() == "exit":
        break
    msg_vector = vectorizer.transform([msg])
    result = model.predict(msg_vector)
    print("Spam ❌" if result[0] == 1 else "Not Spam ✅")
