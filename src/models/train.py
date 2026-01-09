import sys
import os
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.ingestion.market_data import fetch_stock_data
from src.ingestion.sentiment_data import generate_mock_sentiment_data
from src.processing.features import add_technical_indicators
from src.processing.cleaner import clean_data, scale_data
from src.models.sentiment_model import SentimentModel
from src.models.trend_model import TrendPredictionModel
import joblib

def train_pipeline():
    ticker = "AAPL"
    start_date = "2020-01-01"
    end_date = "2023-12-31"
    
    # Ensure models dir exists
    if not os.path.exists('models'):
        os.makedirs('models')
        
    print(f"Starting pipeline for {ticker}...")
    
    # 1. Fetch Data
    df_market = fetch_stock_data(ticker, start_date, end_date)
    if df_market is None:
        print("Failed to fetch market data.")
        return

    # 2. Preprocess Market Data (Features)
    df_market = add_technical_indicators(df_market)
    df_market = clean_data(df_market)
    
    # 3. Generate Mock Sentiment Data & Train Sentiment Model
    print("Generating mock sentiment data...")
    df_sentiment = generate_mock_sentiment_data(start_date, end_date, ticker)
    
    # Train TF-IDF Baseline
    # Create labels: +1 if score > 0, 0 if score == 0, -1 if score < 0
    # For logistic regression, let's just use 1 (pos) and 0 (neg/neutral) for simplicity or multi-class
    # Let's simple binary: Positive (1) vs Negative (0). 
    # Mock data score ranges from -1 to 1.
    df_sentiment['label'] = df_sentiment['Sentiment_Score'].apply(lambda x: 1 if x > 0 else 0)
    
    sent_model = SentimentModel()
    sent_model.build_tfidf_baseline(df_sentiment['Text'], df_sentiment['label'])
    sent_model.save_tfidf('models/tfidf_model.pkl')
    
    # 4. Prepare Data for Market Prediction
    # We need to drop non-numeric columns and Target/Date for X
    # Target is already in df_market from add_technical_indicators
    
    feature_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 
                    'SMA_20', 'SMA_50', 'RSI', 'BB_High', 'BB_Low', 
                    'MACD', 'MACD_Signal', 'Daily_Return']
    
    X = df_market[feature_cols]
    y = df_market['Target']
    
    # Scale Data
    # Note: fitting scaler on full data for demo simplicity, strictly should split first.
    # cleaner.scale_data returns df, scaler
    X, scaler = scale_data(X, feature_cols)
    joblib.dump(scaler, 'models/scaler.pkl')
    
    # 5. Train Market Models
    trend_model = TrendPredictionModel()
    trend_model.train(X, y)
    trend_model.save_models('models/rf_model.pkl', 'models/xgb_model.pkl')
    
    print("Training pipeline completed successfully.")

if __name__ == "__main__":
    train_pipeline()
