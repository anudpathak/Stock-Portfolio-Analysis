# Create a virtual portfolio with 3–5 tickers (e.g., AAPL, MSFT, TSLA).
# Simulate performance of the portfolio:
    # Daily and cumulative returns
    # Sharpe Ratio calculation
    # Risk (volatility)

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from StockAnalysis import fetch_stock_data, get_daily_returns, get_cumulative_returns, get_moving_averages, plot_moving_averages

def calculate_sharpe_ratio(daily_returns, rf = 0.01):
    annual_return = daily_returns.mean() * 252
    annual_volatility = daily_returns.std() * np.sqrt(252)
    sharpe_ratio = (annual_return - rf) / annual_volatility
    return sharpe_ratio

def calculate_volatility(daily_returns):
    return daily_returns.std() * np.sqrt(252)

def allocation_pie_chart(weights, tickers):
    plt.figure(figsize=(8, 6))
    plt.pie(weights, labels=tickers, autopct='%1.1f%%', startangle=140)
    plt.title('Portfolio Allocation')
    plt.axis('equal')  # Equal aspect ratio ensures that pie chart is circular.
    plt.show()

def performance_line_chart(portfolio_data):
    plt.figure(figsize=(14, 7))
    plt.plot(portfolio_data['Cumulative_Return'], label='Cumulative Return', color='blue')
    plt.title('Portfolio Cumulative Returns')
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return')
    plt.legend()
    plt.grid()
    plt.show()

def main():
    tickers = ["NVDA","MSFT","NFLX","QQQ"]
    weights =[0.2, 0.2, 0.2, 0.40]
    start_date = "2025-01-01"
    end_date = "2025-07-01"
    portfolio_data = pd.DataFrame()
    daily_return = None
    for i, ticker in enumerate(tickers):
        data = fetch_stock_data(ticker, start_date, end_date)
        daily = get_daily_returns(data) * weights[i]
        if daily_return is None:
            daily_return = daily
        else:
            daily_return = daily_return.add(daily, fill_value=0)
    portfolio_data['Daily_Return'] = daily_return
    portfolio_data['Cumulative_Return'] = (1 + daily_return).cumprod() - 1
    print(portfolio_data.tail())
    print("Sharpe Ratio:",calculate_sharpe_ratio(daily_return))
    print("Volatility:", calculate_volatility(daily_return))
    allocation_pie_chart(weights, tickers)
    performance_line_chart(portfolio_data)


main()
