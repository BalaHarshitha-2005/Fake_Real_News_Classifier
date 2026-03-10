import streamlit as st
import joblib
import pandas as pd
import feedparser
import urllib.parse
from sklearn.metrics.pairwise import cosine_similarity

# Page config
st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="wide"
)

# Custom CSS for better UI
st.markdown("""
<style>
.main-title {
    font-size:50px !important;
    font-weight:bold;
    text-align:center;
    color:#2E86C1;
}

.subtitle {
    text-align:center;
    font-size:22px;
    color:gray;
}

h3 {
    color: Yellow !important;
}
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h3 class="main-title">📰 Fake News Detection System</h3>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AI-based system to detect fake news and verify with Google News</p>', unsafe_allow_html=True)

# Load model files
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
metrics = joblib.load("metrics.pkl")

# Input section
st.markdown("### Enter News Article")
news = st.text_area("Paste the news article here", height=150)

# Summary function
def summarize(text):
    sentences = text.split(".")
    return ". ".join(sentences[:3])

# Google News verification
def google_news_verification(news_text):

    query = " ".join(news_text.split()[:10])
    encoded_query = urllib.parse.quote(query)

    url = f"https://news.google.com/rss/search?q={encoded_query}"

    feed = feedparser.parse(url)

    headlines = []

    for entry in feed.entries[:5]:
        headlines.append(entry.title)

    if len(headlines) == 0:
        return "No similar news found", []

    texts = headlines + [news_text]

    vectors = vectorizer.transform(texts)

    similarity = cosine_similarity(vectors[-1], vectors[:-1])
    max_similarity = similarity.max()

    if max_similarity > 0.5:
        return "Verified", headlines
    else:
        return "Suspicious", headlines


# Analyze button
if st.button("🔍 Analyze News"):

    if news.strip() == "":
        st.warning("Please enter a news article")
    else:

        news_vec = vectorizer.transform([news])

        prediction = model.predict(news_vec)[0]
        prob = model.predict_proba(news_vec)

        fake_prob = prob[0][0]
        real_prob = prob[0][1]

        # Result section
        st.markdown("## 🔎 Detection Result")

        col1, col2 = st.columns(2)

        with col1:

            if prediction == 1:
                st.success("✅ REAL NEWS")
            else:
                st.error("🚨 FAKE NEWS")

            st.write("### Confidence Scores")

            st.progress(real_prob)
            st.write(f"Real News Probability: {real_prob:.2f}")

            st.progress(fake_prob)
            st.write(f"Fake News Probability: {fake_prob:.2f}")

        with col2:

            chart_data = pd.DataFrame({
                "Label": ["Real", "Fake"],
                "Probability": [real_prob, fake_prob]
            })

            st.bar_chart(chart_data.set_index("Label"))

        # Summary
        st.markdown("## 📄 News Summary")
        st.info(summarize(news))

        # Important words
        st.markdown("## 🔎 Important Words Influencing Prediction")

        feature_names = vectorizer.get_feature_names_out()

        news_vector_array = news_vec.toarray()[0]

        coefficients = model.coef_[0]

        word_importance = news_vector_array * coefficients

        top_positive_idx = word_importance.argsort()[-5:]
        top_negative_idx = word_importance.argsort()[:5]

        positive_words = [feature_names[i] for i in top_positive_idx]
        negative_words = [feature_names[i] for i in top_negative_idx]

        col3, col4 = st.columns(2)

        with col3:
            st.success("Words indicating REAL news")
            st.write(", ".join(positive_words))

        with col4:
            st.error("Words indicating FAKE news")
            st.write(", ".join(negative_words))

        # Google News verification
        st.markdown("## 🌐 Google News Verification")

        verification_result, headlines = google_news_verification(news)

        if verification_result == "Verified":
            st.success("✔ Verified by Google News")
        elif verification_result == "Suspicious":
            st.warning("⚠ Suspicious News (No strong matches)")
        else:
            st.info("No similar news found")

        st.write("### Similar News Headlines")

        for h in headlines:
            st.write("•", h)

        # Metrics
        st.markdown("## 📊 Model Performance")

        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric("Accuracy", f"{metrics['Accuracy']:.2f}")
        metric2.metric("Precision", f"{metrics['Precision']:.2f}")
        metric3.metric("Recall", f"{metrics['Recall']:.2f}")
        metric4.metric("F1 Score", f"{metrics['F1 Score']:.2f}")

        # Workflow
        st.markdown("## ⚙ System Workflow")

        st.write("""
1️⃣ User enters news article  
2️⃣ Text preprocessing and TF-IDF feature extraction  
3️⃣ Logistic Regression model predicts Fake or Real  
4️⃣ Important words influencing prediction are displayed  
5️⃣ Google News verification checks similar headlines  
""")