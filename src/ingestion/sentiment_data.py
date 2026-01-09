import pandas as pd
import numpy as np
import random
from datetime import timedelta, datetime

def generate_mock_sentiment_data(start_date, end_date, ticker):
    """
    Generates mock sentiment data for a given ticker over a date range.
    Simulates News headlines and Social Media posts.
    
    Args:
        start_date (str): Start date 'YYYY-MM-DD'.
        end_date (str): End date 'YYYY-MM-DD'.
        ticker (str): Stock ticker.
        
    Returns:
        pd.DataFrame: DataFrame with columns ['Date', 'Source', 'Text', 'Sentiment_Score']
    """
    date_range = pd.date_range(start=start_date, end=end_date)
    data = []
    
    sources = ['News', 'Twitter', 'Reddit']
    
    # Simple mock headlines/tweets templates
    bullish_templates = [
        f"{ticker} reports strong earnings!",
        f"Analysts upgrade {ticker} to Buy.",
        f"{ticker} launches new revolutionary product.",
        f"Market sentiment turns positive for {ticker}.",
        f"Huge volume spike in {ticker} today!"
    ]
    
    bearish_templates = [
        f"{ticker} faces regulatory scrutiny.",
        f"Disappointing quarterly results for {ticker}.",
        f"CEO of {ticker} steps down amid scandal.",
        f"Competitor eats into {ticker} market share.",
        f"Sell-off continues for {ticker}."
    ]
    
    neutral_templates = [
        f"{ticker} to hold shareholder meeting.",
        f"Market close update: {ticker} stays flat.",
        f"{ticker} announces minor update.",
        f"Trading volume normal for {ticker}.",
        f"Watch list: {ticker} testing support levels."
    ]
    
    for date in date_range:
        # Randomly decide how many items per day (e.g., 5-15)
        num_items = random.randint(5, 15)
        
        for _ in range(num_items):
            source = random.choice(sources)
            
            # Random sentiment choice
            rand_val = random.random()
            if rand_val < 0.4:
                text = random.choice(bullish_templates)
                score = random.uniform(0.1, 1.0) # Positive
            elif rand_val < 0.7:
                text = random.choice(bearish_templates)
                score = random.uniform(-1.0, -0.1) # Negative
            else:
                text = random.choice(neutral_templates)
                score = random.uniform(-0.1, 0.1) # Neutral
                
            data.append({
                'Date': date,
                'Source': source,
                'Text': text,
                'Sentiment_Score': score
            })
            
    df = pd.DataFrame(data)
    return df

if __name__ == "__main__":
    df = generate_mock_sentiment_data("2023-01-01", "2023-01-05", "AAPL")
    print(df.head())
    print("\nDescribe:")
    print(df.describe())
