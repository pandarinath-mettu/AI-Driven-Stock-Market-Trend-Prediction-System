import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from transformers import pipeline
import joblib
import os

class SentimentModel:
    def __init__(self):
        self.tfidf_model = None
        self.bert_pipeline = None

    def build_tfidf_baseline(self, texts, labels):
        """
        Trains a TF-IDF + Logistic Regression model.
        """
        print("Training TF-IDF Baseline...")
        self.tfidf_model = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000)),
            ('clf', LogisticRegression())
        ])
        self.tfidf_model.fit(texts, labels)
        print("TF-IDF Model Trained.")

    def load_bert(self):
        """
        Loads the pre-trained BERT pipeline. 
        Using 'distilbert-base-uncased-finetuned-sst-2-english' for demo speed.
        For financial specific, 'yiyanghkust/finbert-tone' is better but larger.
        """
        print("Loading BERT Pipeline...")
        # device=-1 for CPU, 0 for GPU
        self.bert_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english") 
        print("BERT Pipeline Loaded.")

    def predict_tfidf(self, texts):
        if not self.tfidf_model:
            raise ValueError("TF-IDF model not trained.")
        return self.tfidf_model.predict(texts)

    def predict_bert(self, texts):
        if not self.bert_pipeline:
            self.load_bert()
        
        results = self.bert_pipeline(texts)
        # Convert to numeric score: Positive=1, Negative=-1
        scores = []
        for res in results:
            label = res['label']
            score = res['score']
            if label == 'POSITIVE':
                scores.append(score)
            else:
                scores.append(-score)
        return scores

    def save_tfidf(self, path='models/tfidf_model.pkl'):
        if self.tfidf_model:
            joblib.dump(self.tfidf_model, path)
            
    def load_tfidf(self, path='models/tfidf_model.pkl'):
        if os.path.exists(path):
            self.tfidf_model = joblib.load(path)
        else:
            print("TF-IDF model file not found.")

if __name__ == "__main__":
    # Test
    model = SentimentModel()
    model.load_bert()
    print(model.predict_bert(["Stock is going up!", "Market crash incoming."]))

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import random

class IndianNewsSentiment:
    """
    Analyzes sentiment of Indian financial news using VADER.
    """
    
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()

    def get_sentiment(self, text):
        """Returns compound sentiment score (-1 to 1)."""
        if not text:
            return 0.0
        return self.analyzer.polarity_scores(text)['compound']

    def fetch_and_analyze_news(self, ticker):
        """
        Simulates fetching news for a ticker and analyzing sentiment.
        """
        # Simulated headlines for demo
        headlines = [
            f"{ticker} reports strong Q3 earnings growth.",
            f"Regulatory concerns loom over {ticker}.",
            f"Sensex jumps 500 points, {ticker} leads the rally.",
            f"Analysts downgrade {ticker} due to global headwinds.",
            f"{ticker} announces new strategic partnership."
        ]
        
        # Randomly select a few headlines to simulate changing news
        selected_news = random.sample(headlines, k=3)
        
        avg_sentiment = 0
        analyzed_news = []
        
        for news in selected_news:
            score = self.get_sentiment(news)
            avg_sentiment += score
            analyzed_news.append({"headline": news, "score": score})
            
        if selected_news:
            avg_sentiment /= len(selected_news)
        
        return {
            "average_sentiment": avg_sentiment,
            "news_items": analyzed_news
        }
