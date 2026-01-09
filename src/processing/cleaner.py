import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def clean_data(df):
    """
    Cleans the dataframe by handling missing values.
    
    Args:
        df (pd.DataFrame): Input dataframe.
        
    Returns:
        pd.DataFrame: Cleaned dataframe.
    """
    if df is None or df.empty:
        return df
    
    # Forward fill missing values
    df.fillna(method='ffill', inplace=True)
    # Backward fill ensuring no NaNs remain at start
    df.fillna(method='bfill', inplace=True)
    
    # Drop rows that might still have NaNs (e.g. from indicators calculation window)
    # usually indicators like SMA_50 introduce NaNs at the start.
    df.dropna(inplace=True)
    
    return df

def scale_data(df, columns):
    """
    Scales specified columns using MinMaxScaler.
    
    Args:
        df (pd.DataFrame): Input dataframe.
        columns (list): List of column names to scale.
        
    Returns:
        (pd.DataFrame, scaler): Scaled dataframe and the scaler object.
    """
    scaler = MinMaxScaler()
    df[columns] = scaler.fit_transform(df[columns])
    return df, scaler
