# AI-Driven Stock Trend Prediction and Recommendation System

## Overview
This system predicts stock movements and provides intelligent recommendations using a hybrid approach of Technical Analysis (Market Data) and Sentiment Analysis (News/Social Media).

## Features
- Stock Trend Prediction (Up/Down)
- Sentiment Analysis from News & Social Media
- Buy/Sell/Hold Recommendations
- Interactive Dashboard

## Tech Stack
- Frontend: Streamlit
- Backend: Flask
- ML/AI: Scikit-learn, XGBoost, Transformers (BERT), LSTM
- Data: Yahoo Finance, Simulated News Data

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Run Backend: `python src/backend/app.py`
3. Run Data Pipeline (optional first run): `python src/models/train.py`
4. Run Frontend: `streamlit run src/frontend/dashboard.py`
