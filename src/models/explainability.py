class ExplainableAI:
    """
    Provides simplified explanations for model predictions and technical indicators.
    """

    @staticmethod
    def explain_prediction(prob_buy, technical_data):
        """
        Generates a text explanation based on prediction probability and key indicators.
        """
        explanation = []
        signal = "HOLD"
        
        if prob_buy > 0.6:
            signal = "BUY"
            explanation.append(f"Strong Buy signal detected (Confidence: {prob_buy:.1%}).")
        elif prob_buy < 0.4:
            signal = "SELL"
            explanation.append(f"Sell signal detected (Confidence: {1-prob_buy:.1%}).")
        else:
            explanation.append(f"Market is uncertain (Confidence: {prob_buy:.1%}). Suggest HOLD.")

        # Technical Explanations
        last_row = technical_data.iloc[-1]
        
        # RSI
        rsi = last_row.get('RSI', 50)
        if rsi > 70:
            explanation.append(f"RSI is {rsi:.1f} (Overbought), suggesting a potential price correction.")
        elif rsi < 30:
            explanation.append(f"RSI is {rsi:.1f} (Oversold), suggesting a potential rebound.")
        else:
            explanation.append(f"RSI is Neutral ({rsi:.1f}).")

        # MACD
        macd = last_row.get('MACD_Line', 0)
        signal_line = last_row.get('Signal_Line', 0)
        if macd > signal_line:
             explanation.append("MACD is above the Signal Line, indicating bullish momentum.")
        else:
             explanation.append("MACD is below the Signal Line, indicating bearish momentum.")

        return {
            "signal": signal,
            "explanation": " ".join(explanation),
            "feature_importance": {"RSI": 0.3, "MACD": 0.3, "Trend": 0.4} # Placeholder for actual importance
        }
