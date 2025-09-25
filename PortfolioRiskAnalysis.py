import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

tickers = ["AAPL", "MSFT", "JPM", "XOM", "SPY"]
df = yf.download(tickers, start="2020-01-01", end="2023-01-01")['Close']
df.dropna(inplace=True)
returns = df.pct_change().dropna()

weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
portfolio_returns = returns.dot(weights)

#annualzied returns of portfolio
def annualized_return(r):
    return np.mean(r) * 252 
#annualized volatility
def annualized_vol(r):
    return np.std(r) * np.sqrt(252)

#sharpe ratio
def sharpe_ratio(r, rf=0.01):
    return (annualized_return(r)-rf) / annualized_vol(r)

#sensitivty of portfolio to market movements (beta)
import statsmodels.api as sm

def beta(portfolio_r, market_r):
    X = sm.add_constant(market_r)
    model = sm.OLS(portfolio_r, X).fit()
    return model.params[1]

def max_drawdown(r):
    wealth = (1 + r).cumprod()
    peak = wealth.cummax()
    dd = (wealth / peak) -1
    return dd.min()

def var(r, level=5):
    return np.percentile(r, level)

def cvar(r, level=5):
    cutoff = np.percentile(r, level)
    return r[r <= cutoff].mean()

results = {}
for name, series in returns.items():
    results[name] = {
        "Return": annualized_return(series),
        "Vol": annualized_vol(series),
        "Sharpe": sharpe_ratio(series),
        "MaxDD": max_drawdown(series),
        "VaR(95)": var(series),
        "CVaR(95)": cvar(series)
    }

results["Portfolio"] = {
    "Return": annualized_return(portfolio_returns),
    "Vol": annualized_vol(portfolio_returns),
    "Sharpe": sharpe_ratio(portfolio_returns),
    "MaxDD": max_drawdown(portfolio_returns),
    "VaR(95)": var(portfolio_returns),
    "CVaR(95)": cvar(portfolio_returns)
}

metrics = pd.DataFrame(results).T

#plot 1
import matplotlib.pyplot as plt

# Cumulative wealth of each asset + portfolio
plt.figure(figsize=(10,6))
(1 + returns).cumprod().plot(ax=plt.gca(), lw=1.2)
(1 + portfolio_returns).cumprod().plot(ax=plt.gca(), lw=2, color="black", label="Portfolio")

plt.title("Cumulative Returns")
plt.xlabel("Date")
plt.ylabel("Growth of $1")
plt.legend()
plt.grid(True)
plt.show()

#plot 2
plt.figure(figsize=(10,4))

wealth = (1 + portfolio_returns).cumprod()
peak = wealth.cummax()
drawdown = (wealth/peak) - 1   # same as (wealth - peak)/peak

drawdown.plot(ax=plt.gca(), color="red")

plt.title("Portfolio Drawdown")
plt.xlabel("Date")
plt.ylabel("Drawdown")
plt.grid(True)
plt.show()

#plot 3
plt.figure(figsize=(8,6))

sc = plt.scatter(metrics["Vol"], metrics["Return"], s=100, alpha=0.8, c=metrics["Sharpe"], cmap="viridis")

for label, row in metrics.iterrows():
    plt.annotate(label, (row["Vol"], row["Return"]), xytext=(6,6), textcoords="offset points")

plt.xlabel("Annualized Volatility (Risk)")
plt.ylabel("Annualized Return")
plt.title("Risk-Return Scatter Plot")
plt.colorbar(sc, label="Sharpe Ratio")
plt.grid(True)
plt.show()
