import streamlit as st
import joblib

# Load trained model
model = joblib.load("sentiment_model.pkl")

# Page title
st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="🎬"
)

st.title("🎬 Movie Review Sentiment Analysis")
st.write("Enter a movie review and the model will predict its sentiment.")

# User input
review = st.text_area(
    "Enter your movie review:",
    placeholder="Example: This movie was amazing and I really enjoyed it!"
)

# Prediction button
if st.button("Predict Sentiment"):

    if review.strip():

        prediction = model.predict([review])[0]

        if prediction == "positive":
            st.success("😊 Positive Sentiment")
        else:
            st.error("😞 Negative Sentiment")

    else:
        st.warning("Please enter a review first.")