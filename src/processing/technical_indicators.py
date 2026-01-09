import pandas as pd
import numpy as np

class TechnicalIndicators:
    """
    Computes technical indicators for stock market data.
    """
    
    @staticmethod
    def add_all_indicators(df):
        """
        Adds all available technical indicators to the DataFrame.
        Expected format: ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        """
        df = df.copy()
        df = TechnicalIndicators.calculate_rsi(df)
        df = TechnicalIndicators.calculate_macd(df)
        df = TechnicalIndicators.calculate_bollinger_bands(df)
        df = TechnicalIndicators.calculate_sma(df)
        df = TechnicalIndicators.calculate_ema(df)
        df = TechnicalIndicators.calculate_volatility(df)
        return df

    @staticmethod
    def calculate_rsi(df, window=14):
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        # Fill NaN values carefully
        df['RSI'] = df['RSI'].fillna(50)
        return df

    @staticmethod
    def calculate_macd(df, short_window=12, long_window=26, signal_window=9):
        df['MACD_Line'] = df['Close'].ewm(span=short_window, adjust=False).mean() - \
                          df['Close'].ewm(span=long_window, adjust=False).mean()
        df['Signal_Line'] = df['MACD_Line'].ewm(span=signal_window, adjust=False).mean()
        df['MACD_Histogram'] = df['MACD_Line'] - df['Signal_Line']
        return df

    @staticmethod
    def calculate_bollinger_bands(df, window=20, num_std=2):
        df['BB_Mid'] = df['Close'].rolling(window=window).mean()
        df['BB_Std'] = df['Close'].rolling(window=window).std()
        df['BB_Upper'] = df['BB_Mid'] + (df['BB_Std'] * num_std)
        df['BB_Lower'] = df['BB_Mid'] - (df['BB_Std'] * num_std)
        return df

    @staticmethod
    def calculate_sma(df, windows=[50, 200]):
        for window in windows:
            df[f'SMA_{window}'] = df['Close'].rolling(window=window).mean()
        return df

    @staticmethod
    def calculate_ema(df, windows=[20]):
        for window in windows:
            df[f'EMA_{window}'] = df['Close'].ewm(span=window, adjust=False).mean()
        return df

    @staticmethod
    def calculate_volatility(df, window=21):
        # Daily Log Returns
        df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
        # Annualized Volatility
        df['Volatility'] = df['Log_Return'].rolling(window=window).std() * np.sqrt(252)
        return df
