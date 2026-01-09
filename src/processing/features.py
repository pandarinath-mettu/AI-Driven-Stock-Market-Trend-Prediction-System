import pandas as pd
import numpy as np
import ta

def add_technical_indicators(df):
    """
    Adds technical indicators to the stock dataframe.
    
    Args:
        df (pd.DataFrame): Dataframe with 'Close', 'High', 'Low', 'Volume' columns.
        
    Returns:
        pd.DataFrame: Dataframe with added technical indicators.
    """
    if df is None or df.empty:
        return df
    
    df = df.copy()
    
    # Sort by date just in case
    if 'Date' in df.columns:
        df.sort_values('Date', inplace=True)
    
    # Simple Moving Average (SMA)
    df['SMA_20'] = ta.trend.sma_indicator(df['Close'], window=20)
    df['SMA_50'] = ta.trend.sma_indicator(df['Close'], window=50)
    
    # Relative Strength Index (RSI)
    df['RSI'] = ta.momentum.rsi(df['Close'], window=14)
    
    # Bollinger Bands
    indicator_bb = ta.volatility.BollingerBands(close=df['Close'], window=20, window_dev=2)
    df['BB_High'] = indicator_bb.bollinger_hband()
    df['BB_Low'] = indicator_bb.bollinger_lband()
    
    # MACD
    indicator_macd = ta.trend.MACD(close=df['Close'])
    df['MACD'] = indicator_macd.macd()
    df['MACD_Signal'] = indicator_macd.macd_signal()
    
    # Daily Returns
    df['Daily_Return'] = df['Close'].pct_change()
    
    # Target: 1 if Next Day Close > Current Day Close, else 0
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    return df

if __name__ == "__main__":
    # Test with dummy data
    data = {
        'Close': np.random.rand(100) * 100,
        'High': np.random.rand(100) * 100,
        'Low': np.random.rand(100) * 100,
        'Volume': np.random.randint(1000, 10000, 100)
    }
    df = pd.DataFrame(data)
    df = add_technical_indicators(df)
    print(df.tail())
