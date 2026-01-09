import pandas as pd
import numpy as np
import joblib
import os
from src.ingestion.market_data import fetch_stock_data
from src.ingestion.sentiment_data import generate_mock_sentiment_data
from src.processing.features import add_technical_indicators
from src.processing.cleaner import clean_data, scale_data
from src.models.sentiment_model import SentimentModel
from src.models.trend_model import TrendPredictionModel
from datetime import datetime, timedelta

class DecisionEngine:
    def __init__(self, models_dir='models'):
        self.models_dir = models_dir
        self.trend_model = TrendPredictionModel()
        self.sentiment_model = SentimentModel()
        self.scaler = None
        
        # Load models
        try:
            self.trend_model.load_models(
                os.path.join(models_dir, 'rf_model.pkl'),
                os.path.join(models_dir, 'xgb_model.pkl')
            )
            self.sentiment_model.load_tfidf(os.path.join(models_dir, 'tfidf_model.pkl'))
            # BERT loads on demand or we can preload
            # self.sentiment_model.load_bert() 
            
            if os.path.exists(os.path.join(models_dir, 'scaler.pkl')):
                self.scaler = joblib.load(os.path.join(models_dir, 'scaler.pkl'))
        except Exception as e:
            print(f"Warning: Models not fully loaded. {e}")

    def analyze_stock(self, ticker, risk_profile='Medium'):
        """
        Full analysis pipeline for a ticker.
        """
        # 1. Fetch recent data (last 60 days for indicators)
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=100)).strftime('%Y-%m-%d')
        
        df = fetch_stock_data(ticker, start_date, end_date)
        if df is None:
            return {"error": "Invalid Ticker or No Data"}
        
        # 2. Process Data
        df = add_technical_indicators(df)
        df = clean_data(df)
        
        if df.empty:
            return {"error": "Not enough data for processing"}

        # Prepare last row for prediction
        feature_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 
                        'SMA_20', 'SMA_50', 'RSI', 'BB_High', 'BB_Low', 
                        'MACD', 'MACD_Signal', 'Daily_Return']
        
        last_row = df.iloc[[-1]][feature_cols].copy()
        
        # Scale
        if self.scaler:
            last_row_scaled = self.scaler.transform(last_row) # using transform not fit_transform
        else:
            last_row_scaled = last_row # Fallback
            
        # 3. Market Prediction
        trend_prob = self.trend_model.predict(last_row_scaled)[0] # Probability of Up
        trend_signal = "Up" if trend_prob > 0.5 else "Down"
        
        # 4. Sentiment Analysis
        # Fetch fresh mock news
        news_df = generate_mock_sentiment_data(
            (datetime.now() - timedelta(days=2)).strftime('%Y-%m-%d'),
            end_date,
            ticker
        )
        
        sentiment_score = 0
        sentiment_summary = "Neutral"
        
        if not news_df.empty:
            # Use BERT for high quality
            scores = self.sentiment_model.predict_bert(news_df['Text'].tolist())
            avg_score = np.mean(scores)
            sentiment_score = avg_score
            
            if avg_score > 0.2: sentiment_summary = "Positive"
            elif avg_score < -0.2: sentiment_summary = "Negative"
        
        # 5. Recommendation Logic
        recommendation = "Hold"
        reason = []
        
        # Weighted Score: 60% Market, 40% Sentiment
        # Normalize trend_prob to -1 to 1 (0.5 is 0) -> (p - 0.5) * 2
        trend_score_norm = (trend_prob - 0.5) * 2 
        
        final_score = (0.6 * trend_score_norm) + (0.4 * sentiment_score)
        
        reason.append(f"Market Trend is {trend_signal} (Confidence: {trend_prob:.2f}).")
        reason.append(f"Sentiment is {sentiment_summary} (Score: {sentiment_score:.2f}).")
        
        # Risk Profile Adjustment
        # Low Risk: Needs very high score to Buy, quick to Sell
        # High Risk: Lower threshold for Buy
        
        threshold_buy = 0.3
        threshold_sell = -0.3
        
        if risk_profile == 'Low':
            threshold_buy = 0.6
            threshold_sell = -0.2
        elif risk_profile == 'High':
            threshold_buy = 0.15
            threshold_sell = -0.4
            
        if final_score > threshold_buy:
            recommendation = "Buy"
        elif final_score < threshold_sell:
            recommendation = "Sell"
            
        return {
            "ticker": ticker,
            "current_price": df.iloc[-1]['Close'],
            "trend": trend_signal,
            "trend_prob": float(trend_prob),
            "sentiment": sentiment_summary,
            "sentiment_score": float(sentiment_score),
            "recommendation": recommendation,
            "final_score": float(final_score),
            "reasons": reason,
            "plot_data": df[['Date', 'Close', 'SMA_20', 'SMA_50']].tail(50).to_dict(orient='records')
        }
