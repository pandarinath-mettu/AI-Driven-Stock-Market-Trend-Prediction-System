# Viva Questions & Answers

## Q1: Why did you choose an Ensemble model (RF + XGBoost + LSTM) instead of just one?
**Answer**: Each model has strengths. Random Forest handles non-linear data well and is less prone to overfitting. XGBoost provides high accuracy on tabular data. LSTM is specifically designed for time-series and sequential data. Combining them allows the system to capture different patterns (structural vs temporal) and improves overall robustness.

## Q2: How does your system handle Indian Stock Market data?
**Answer**: We use the `yfinance` library which supports Yahoo Finance API. By appending `.NS` (for NSE) or `.BO` (for BSE) to the stock symbol (e.g., `TCS.NS`), we can fetch real-time and historical data for Indian companies.

## Q3: What is the role of Sentiment Analysis in your project?
**Answer**: Stock prices are not just driven by numbers but also by news and market psychology. We use the VADER sentiment analysis tool to score news headlines. A negative sentiment score can lower the overall confidence of a "Buy" signal or increase the "Risk Score", providing a protective layer for the user.

## Q4: How is the "Risk Score" calculated?
**Answer**: It is a composite weighted score derived from:
1.  **Volatility**: Standard deviation of daily returns.
2.  **RSI**: Extreme values (>70 or <30) indicate potential reversal risks.
3.  **Sentiment**: Negative news increases the risk score.

## Q5: Explain the LSTM component in your model.
**Answer**: LSTM (Long Short-Term Memory) is a Recurrent Neural Network (RNN). Unlike standard feed-forward networks, it has "memory" cells that can store information over time sequences. This makes it ideal for predicting stock trends where past price patterns (sequence) influence future movements.
