import yfinance as yf
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint
import matplotlib.pyplot as plt

# Fetch 3 years of daily closing prices
tickers = ["XOM", "CVX"]
data = yf.download(tickers, start="2021-01-01", end="2024-01-01")['Close']
data = data.dropna()

asset1, asset2 = tickers[0], tickers[1]

# Run the cointegration test
score, p_value, _ = coint(data[asset1], data[asset2])

print(f"Cointegration p-value: {p_value:.4f}")

if p_value < 0.05:
    print("The pair is cointegrated! We can trade them.")
else:
    print("Not cointegrated. Stop here and find a new pair.")
    
# 1. Find the hedge ratio (beta) using OLS regression
X = sm.add_constant(data[asset2]) # Independent variable
Y = data[asset1]                   # Dependent variable
model = sm.OLS(Y, X).fit()
hedge_ratio = model.params.iloc[1]

# 2. Calculate the spread
spread = Y - (hedge_ratio * data[asset2])

# 3. Calculate the rolling Z-score (using a 30-day moving window)
window = 30
spread_mean = spread.rolling(window=window).mean()
spread_std = spread.rolling(window=window).std()

data['Z_Score'] = (spread - spread_mean) / spread_std

# Initialize signal columns
data['Position'] = np.nan

# Generate Long/Short signals based on thresholds
data.loc[data['Z_Score'] > 2, 'Position'] = -1  # Short the spread
data.loc[data['Z_Score'] < -2, 'Position'] = 1   # Long the spread

# Exit condition (approaching zero)
data.loc[abs(data['Z_Score']) < 0.5, 'Position'] = 0 

# Forward fill signals so we hold the position until the exit condition is met
data['Position'] = data['Position'].ffill().fillna(0)

##Backtesting the strategy
# Shift positions by 1 day to simulate buying the next open
data['Position'] = data['Position'].shift(1)

# Calculate daily returns for both assets
data[f'{asset1}_Returns'] = data[asset1].pct_change()
data[f'{asset2}_Returns'] = data[asset2].pct_change()

# The return of the spread is Asset1's return minus (hedge_ratio * Asset2's return)
spread_returns = data[f'{asset1}_Returns'] - (hedge_ratio * data[f'{asset2}_Returns'])

# Multiply by our position (1, -1, or 0)
data['Strategy_Returns'] = spread_returns * data['Position']

# Calculate cumulative returns
data['Cumulative_Returns'] = (1 + data['Strategy_Returns']).cumprod()

# Plot the results
plt.figure(figsize=(10,5))
plt.plot(data['Cumulative_Returns'], label='Pairs Trading Strategy Returns')
plt.title(f'Statistical Arbitrage: {asset1} & {asset2}')
plt.xlabel('Date')
plt.ylabel('Cumulative Returns')
plt.legend()
plt.grid(True)
plt.show()