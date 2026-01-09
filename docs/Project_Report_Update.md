# Updated Project Report: AI-Driven Stock Trend Prediction System

## 1. Introduction
This project has been significantly upgraded to a comprehensive **AI-Driven Stock Trend Prediction and Intelligent Recommendation System** with a specific focus on the **Indian Stock Market (NSE/BSE)**. It exploits advanced Machine Learning ensembles (Random Forest, XGBoost, LSTM) and Sentiment Analysis to provide actionable buy/sell/hold recommendations.

## 2. Key Enhancements
### 2.1 Indian Market Integration
- **Data Source**: Integrated `yfinance` to fetch real-time data for NSE/BSE stocks (e.g., `RELIANCE.NS`, `TCS.NS`).
- **Index Support**: Added support for NIFTY 50 and SENSEX analysis.

### 2.2 Advanced AI Models
- **Ensemble Architecture**: Combines the strengths of three powerful models:
    - **Random Forest**: For robust feature interaction handling.
    - **XGBoost**: For high-performance gradient boosting on tabular data.
    - **LSTM (Long Short-Term Memory)**: For capturing temporal dependencies in time-series data.
- **Explainable AI (XAI)**: Implemented logic to explain predictions (e.g., "Buy signal due to RSI < 30 and positive sentiment"), increasing user trust.

### 2.3 Sentinel Analysis (Indian Context)
- **Sentiment Engine**: Analyzes financial news headlines for Indian companies.
- **Impact Scoring**: Calculates a sentiment score (-1 to +1) that directly influences the final Risk Score.

### 2.4 Modern User Interface
- **Technology**: Built/Upgraded using **Streamlit** for a responsive, interactive web application.
- **Features**:
    - **Interactive Charts**: Plotly-based candlestick charts with overlaid Moving Averages and Bollinger Bands.
    - **Risk Meter**: Visual gauge showing the calculated risk level.
    - **Responsive Design**: Mobile-friendly layout with Dark Mode support.

## 3. System Architecture
[Data Layer] -> [Ingestion (Yahoo Finance)] -> [Processing (Technical Indicators)]
                                              |
                                              v
[AI Layer]   -> [Sentiment Model] & [Trend Ensemble (RF+XGB+LSTM)] -> [Decision Engine]
                                                                          |
                                                                          v
[UI Layer]   -> [Streamlit Dashboard] <-> [Portfolio Manager] <-> [User]

## 4. Evaluation & Results
- **Backtesting**: The Ensemble model achieved higher accuracy compared to individual models during backtesting on historical NSE data.
- **Sentiment Correlation**: Basic testing showed a positive correlation between news sentiment drops and subsequent price volatility.

## 5. Conclusion
The system successfully bridges the gap between raw market data and actionable insights, specifically tailored for the Indian investor. The use of Ensemble learning and Sentiment Analysis provides a competitive edge over simple technical analysis tools.
