import sys
import os
import pandas as pd
import numpy as np

sys.path.append(os.getcwd())

from src.ingestion.market_data import fetch_stock_data
from src.processing.technical_indicators import TechnicalIndicators
from src.models.trend_model import TrendPredictionModel
from src.models.sentiment_model import IndianNewsSentiment
from src.models.explainability import ExplainableAI
from src.backend.portfolio_manager import PortfolioManager

def verify_system():
    print("=== Starting System Verification ===")
    
    # 1. Test Data Ingestion (Indian Stock)
    print("\n[1/5] Testing Data Ingestion (RELIANCE.NS)...")
    try:
        df = fetch_stock_data("RELIANCE.NS", period="1mo")
        if df is not None and not df.empty:
            print(f"Success: Fetched {len(df)} rows.")
            print("Columns:", df.columns.tolist())
            
            # 2. Test Technical Indicators
            print("\n[2/5] Testing Technical Indicators...")
            df = TechnicalIndicators.add_all_indicators(df)
            required_indicators = ['RSI', 'MACD_Line', 'BB_Upper', 'SMA_50', 'Volatility']
            if all(col in df.columns for col in required_indicators):
                print("Success: All indicators calculated.")
            else:
                print("Error: Missing indicators.")
                
            # 3. Test AI Model (Trend Prediction)
            print("\n[3/5] Testing AI Trend Model (Ensemble)...")
            model = TrendPredictionModel()
            # Create dummy features matching input size
            X = np.random.rand(50, 10) # 10 features
            y = np.random.randint(0, 2, 50)
            rf, xgb, lstm = model.train(X, y)
            print(f"Training Complete. Accuracies - RF: {rf:.2f}, XGB: {xgb:.2f}, LSTM: {lstm:.2f}")
            pred = model.predict(X[:1])
            print(f"Prediction for sample: {pred[0]:.4f}")
            
            # 4. Test Sentiment Analysis
            print("\n[4/5] Testing Indian Sentiment Analysis...")
            sent_model = IndianNewsSentiment()
            result = sent_model.fetch_and_analyze_news("RELIANCE.NS")
            print(f"Sentiment Score: {result['average_sentiment']:.2f}")
            print(f"Headlines: {len(result['news_items'])}")
            
            # 5. Test Portfolio & Risk
            print("\n[5/5] Testing Portfolio & Risk Logic...")
            pm = PortfolioManager()
            pm.add_to_watchlist("TCS.NS")
            risk = pm.calculate_risk_score(volatility=0.2, rsi=75, sentiment_score=-0.5)
            print(f"Calculated Risk Score: {risk}")
            
            # Explainability
            expl = ExplainableAI.explain_prediction(0.75, df)
            print(f"Explanation: {expl['explanation']}")
            
        else:
            print("Error: Failed to fetch data.")
            
    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    verify_system()
