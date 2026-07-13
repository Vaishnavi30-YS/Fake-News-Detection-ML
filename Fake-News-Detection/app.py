import streamlit as st
import pickle
import re
import string

# Load model and vectorizer
model = pickle.load(open("fake_news_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    text = text.strip()
    return text

# Page settings
st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="centered"
)
hide_menu = """
<style>
#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}
</style>
"""

st.markdown(hide_menu, unsafe_allow_html=True)

# Sidebar
st.sidebar.title("📌 Project Information")
st.sidebar.write("**Developer:** Vaishnavi Y S")
st.sidebar.write("**Algorithm:** Logistic Regression")
st.sidebar.write("**Feature Extraction:** TF-IDF")
st.sidebar.write("**Language:** Python")
st.sidebar.write("**Framework:** Streamlit")
st.sidebar.write("**Dataset:** Fake.csv & True.csv")
st.sidebar.write("**Accuracy:** 98.17%")

# Title
st.title("📰 Fake News Detection using Machine Learning")

st.markdown("""
### 🤖 Machine Learning Powered News Classifier

This application predicts whether a news article is **Fake** or **Real** using:

- 🔤 TF-IDF Vectorization
- 🤖 Logistic Regression
- 📊 Machine Learning

Paste a news article below and click **Predict**.
""")

# Input
news = st.text_area(
    "📰 Enter News Article",
    height=250,
    placeholder="Paste the complete news article here..."
)

# Predict
if st.button("Predict"):
    
    if news.strip() == "":
        st.warning("⚠️ Please enter a news article.")

    else:
        cleaned_news = clean_text(news)
        news_vector = vectorizer.transform([cleaned_news])

        with st.spinner("🔍 Analyzing article..."):
            prediction = model.predict(news_vector)
            probability = model.predict_proba(news_vector)

        if prediction[0] == 0:
            st.error("🚨 Prediction: Fake News")
            st.warning("This article appears to contain misinformation or misleading content.")

        else:
            st.success("✅ Prediction: Real News")
            st.info("This article appears to be from a reliable source.")

            