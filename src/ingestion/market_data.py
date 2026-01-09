import yfinance as yf
import pandas as pd
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def fetch_stock_data(ticker, period="2y"):
    """
    Fetches historical stock data from Yahoo Finance.

    Args:
        ticker (str): Stock ticker symbol (e.g., 'RELIANCE.NS', '^NSEI').
        period (str): Data period to download (e.g., '1y', '2y', 'max').
    
    Returns:
        pd.DataFrame: DataFrame containing stock data with columns: Open, High, Low, Close, Volume.
    """
    try:
        # Auto-append .NS for common Indian stocks if no suffix is present and it's not an index
        if not ticker.startswith('^') and '.' not in ticker and len(ticker) > 0:
             # Basic heuristic: if it looks like an Indian large cap, assume NSE. 
             # However, safer to just log this behavior or let user provide full ticker.
             # For now, we will leave it to the user but support the logic if needed later.
             pass

        logging.info(f"Fetching data for {ticker} for period {period}...")
        stock_data = yf.download(ticker, period=period, progress=False)

        if stock_data.empty:
            logging.warning(f"No data found for {ticker}.")
            return None

        # Handle different yfinance return structures
        if isinstance(stock_data.columns, pd.MultiIndex):
            stock_data.columns = stock_data.columns.get_level_values(0)

        # Reset index to ensure Date is a column
        stock_data.reset_index(inplace=True)

        # Standardize columns
        stock_data.rename(columns={'Date': 'Date', 'Open': 'Open', 'High': 'High', 'Low': 'Low', 'Close': 'Close', 'Volume': 'Volume'}, inplace=True)
        
        # Verify required columns exist
        required_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        if not all(col in stock_data.columns for col in required_cols):
             logging.error(f"Missing columns in fetched data. Columns: {stock_data.columns}")
             return None
             
        stock_data = stock_data[required_cols]

        logging.info(f"Successfully fetched {len(stock_data)} records for {ticker}.")
        return stock_data

    except Exception as e:
        logging.error(f"Error fetching data for {ticker}: {e}")
        return None

if __name__ == "__main__":
    # Test the function
    df = fetch_stock_data("AAPL", "2023-01-01", "2023-12-31")
    if df is not None:
        print(df.head())
