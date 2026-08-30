# 🎬 Sentiment Analysis using Machine Learning

## 📌 Project Overview

This project predicts whether a movie review expresses a positive or negative sentiment using Machine Learning.

The project uses Natural Language Processing (NLP) techniques to convert text into numerical features and Logistic Regression to classify the sentiment.

## 📊 Dataset

The project uses the IMDb Movie Reviews dataset.

- Total Reviews: 50,000
- Positive Reviews: 25,000
- Negative Reviews: 25,000
- Missing Values: 0

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Joblib
- Streamlit

## 🤖 Machine Learning Model

The following steps are used:

1. Load the IMDb dataset
2. Split the dataset into training and testing sets
3. Convert review text into numerical features using TF-IDF
4. Train a Logistic Regression model
5. Evaluate the model
6. Save the trained model using Joblib
7. Create a Streamlit web application for predictions

## 📈 Model Performance

The model achieved an accuracy of **89.66%** on the test dataset.

## 🌐 Streamlit Application

The application allows users to enter a movie review and predicts whether the sentiment is:

- 😊 Positive
- 😞 Negative

## 📁 Project Structure

```text
Sentiment_Analysis/
│
├── app.py
├── sentiment_analysis.py
├── sentiment_model.pkl
├── imdb dataset.csv
├── requirements.txt
└── README.md