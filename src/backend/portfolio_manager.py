import pandas as pd
import numpy as np

class PortfolioManager:
    """
    Manages user watchlist and simulates portfolio performance.
    """
    def __init__(self):
        self.watchlist = []
        self.holdings = {} # {ticker: {'qty': 10, 'avg_price': 100}}

    def add_to_watchlist(self, ticker):
        if ticker not in self.watchlist:
            self.watchlist.append(ticker)
            return True
        return False

    def remove_from_watchlist(self, ticker):
        if ticker in self.watchlist:
            self.watchlist.remove(ticker)
            return True
        return False
        
    def get_watchlist(self):
        return self.watchlist

    def calculate_risk_score(self, volatility, rsi, sentiment_score):
        """
        Calculates a composite risk score (0-100).
        High Score = High Risk.
        """
        # Normalize volatility (assuming daily vol usually < 0.03, annualized ~0.5)
        # Volatility input is expected to be annualized. > 30% is high.
        risk_vol = min(volatility * 100 * 2, 60) # Capped at 60
        
        # RSI Risk: >70 (Overbought) or <30 (Oversold) is risky in specific ways
        # Here we consider extreme RSI as higher risk of reversal
        risk_rsi = 0
        if rsi > 70 or rsi < 30:
            risk_rsi = 20
        else:
            risk_rsi = 5
            
        # Sentiment Risk: Negative sentiment increases risk perception
        risk_sent = 0
        if sentiment_score < -0.2:
            risk_sent = 20
        elif sentiment_score < 0.2:
            risk_sent = 10
            
        total_risk = risk_vol + risk_rsi + risk_sent
        return min(total_risk, 100)

    def simulate_portfolio(self, current_prices):
        """
        Calculates current portfolio value based on holdings and real-time prices.
        """
        total_value = 0
        details = []
        
        for ticker, data in self.holdings.items():
            qty = data['qty']
            avg_price = data['avg_price']
            curr_price = current_prices.get(ticker, avg_price)
            
            pnl = (curr_price - avg_price) * qty
            pnl_pct = (pnl / (avg_price * qty)) * 100
            
            val = curr_price * qty
            total_value += val
            
            details.append({
                "Ticker": ticker,
                "Qty": qty,
                "Avg Price": avg_price,
                "Current Price": curr_price,
                "P&L": pnl,
                "P&L %": pnl_pct
            })
            
        return {
            "total_value": total_value,
            "details": details
        }
