import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

st.title("📧 Spam Mail Classifier")

# Step 1: Load Dataset
@st.cache_data
def load_data():
    # Simple dataset (spam/ham)
    data = {
        "label": ["ham", "spam", "ham", "ham", "spam", "spam", "ham"],
        "message": [
            "Hi, how are you?",
            "Congratulations! You've won a free iPhone, click here.",
            "Are we meeting tomorrow?",
            "Lunch at 1 pm?",
            "You have been selected for a lottery prize.",
            "Win money instantly!!!",
            "See you at the game tonight."
        ]
    }
    return pd.DataFrame(data)

df = load_data()

st.subheader("Sample Dataset")
st.write(df)

# Step 2: Feature Engineering
X = df["message"]
y = df["label"]

vectorizer = CountVectorizer()
X_vec = vectorizer.fit_transform(X)

# Step 3: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

# Step 4: Model Training
model = MultinomialNB()
model.fit(X_train, y_train)

# Step 5: Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

st.subheader("📊 Model Accuracy")
st.write(f"Accuracy: **{accuracy*100:.2f}%**")

# Step 6: User Input for Prediction
st.subheader("✉️ Test Your Own Message")
user_input = st.text_area("Enter a message to classify:", "Congratulations! You won a free ticket.")

if st.button("Predict"):
    input_vec = vectorizer.transform([user_input])
    prediction = model.predict(input_vec)[0]
    if prediction == "spam":
        st.error("🚨 This looks like SPAM!")
    else:
        st.success("✅ This looks like HAM (Not Spam).")
