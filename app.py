import streamlit as st
import joblib
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download('stopwords')
nltk.download('punkt')

st.title("📰 Fake News Detector")

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def predict_news(text):
    vectorized_text = vectorizer.transform([text])
    prediction = model.predict(vectorized_text)
    return "Fake News" if prediction[0] == 0 else "Real News"

user_input = st.text_area("Enter the news article text:")
if st.button("Check"):
    result = predict_news(user_input)
    st.success(f"Prediction: {result}")