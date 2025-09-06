# Stock Analysis Tool

# Use the yfinance library to fetch historical stock data.

# Calculate and plot:
# - Daily returns
# - Cumulative returns
# - Moving averages (e.g., 20-day, 50-day)

# Visualize trends using matplotlib

import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def fetch_stock_data(ticker, start_date, end_date):
    data = yf.download(ticker, start=start_date, end=end_date)
    return data

def get_daily_returns(data):
    data['Daily_Return'] = data['Close'].pct_change()
    return data['Daily_Return']

def get_cumulative_returns(data):
    data['Cumulative_Return'] = (1 + data['Daily_Return']).cumprod() - 1
    return data['Cumulative_Return']

def get_moving_averages(data):
    data['SMA_10'] = data['Close'].rolling(window=10).mean()
    data['SMA_20'] = data['Close'].rolling(window=20).mean()
    data['SMA_50'] = data['Close'].rolling(window=50).mean()
    data['SMA_200'] = data['Close'].rolling(window=200).mean()

    print(data[['Close', 'SMA_10', 'SMA_20', 'SMA_50']].tail())

def plot_moving_averages(data):
    plt.figure(figsize=(14, 7))
    plt.plot(data['Close'], label='Close Price', color='blue')
    plt.plot(data['SMA_10'], label='10-Day SMA', color='orange')
    plt.plot(data['SMA_20'], label='20-Day SMA', color='green')
    plt.plot(data['SMA_50'], label='50-Day SMA', color='red')
    plt.title('Stock Price and Moving Averages')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.show()

def main():
    stock = input("Enter stock symbol (e.g., AAPL): ")
    start_date = input("Enter start date (YYYY-MM-DD): ")
    end_date = input("Enter end date (YYYY-MM-DD): ")
    data = fetch_stock_data(stock, start_date, end_date)
    get_daily_returns(data)
    get_cumulative_returns(data)
    get_moving_averages(data)
    print(data.head())
    plot_moving_averages(data)

if __name__ == "__main__":
    main()
