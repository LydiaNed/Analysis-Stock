#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf

tesla = yf.download("TSLA", start="2020-01-01", end="2025-01-01")
lvmh = yf.download("MC.PA", start="2020-01-01", end="2025-01-01")

print(tesla.head())
print(lvmh.head())

plt.figure(figsize=(12,6))

plt.plot(tesla["Close"], label="Tesla")
plt.plot(lvmh["Close"], label="LVMH")

plt.title("Tesla vs LVMH")
plt.legend()
plt.show()


# In[3]:


tesla_norm = tesla["Close"] / tesla["Close"].iloc[0]
lvmh_norm = lvmh["Close"] / lvmh["Close"].iloc[0]

plt.figure(figsize=(12,6))

plt.plot(tesla_norm, label="Tesla (performance)")
plt.plot(lvmh_norm, label="LVMH (performance)")

plt.title("Performance comparée Tesla vs LVMH")
plt.ylabel("Performance (base 1)")
plt.legend()
plt.show()


# In[6]:


data = tesla[["Close"]].rename(columns={"Close": "Tesla"}).join(
    lvmh[["Close"]].rename(columns={"Close": "LVMH"}),
    how="inner"
)


data["Tesla_norm"] = data["Tesla"] / data["Tesla"].iloc[0]
data["LVMH_norm"] = data["LVMH"] / data["LVMH"].iloc[0]

data["Portfolio"] = 0.5 * data["Tesla_norm"] + 0.5 * data["LVMH_norm"]

plt.figure(figsize=(12,6))

plt.plot(data["Tesla_norm"], label="Tesla")
plt.plot(data["LVMH_norm"], label="LVMH")
plt.plot(data["Portfolio"], label="Portefeuille 50/50", linewidth=3)

plt.title("Tesla vs LVMH vs Portefeuille")
plt.legend()
plt.show()


print("Tesla rendement :", data["Tesla_norm"].iloc[-1] - 1)
print("LVMH rendement :", data["LVMH_norm"].iloc[-1] - 1)
print("Portefeuille rendement :", data["Portfolio"].iloc[-1] - 1)


# In[7]:


tesla_tsr = data["Tesla_norm"].iloc[-1] - 1
lvmh_tsr = data["LVMH_norm"].iloc[-1] - 1
portfolio_tsr = data["Portfolio"].iloc[-1] - 1

print("TSR Tesla :", tesla_tsr)
print("TSR LVMH :", lvmh_tsr)
print("TSR Portfolio :", portfolio_tsr)


# In[8]:


import numpy as np

n_years = (data.index[-1] - data.index[0]).days / 365

tesla_cagr = (data["Tesla_norm"].iloc[-1])**(1/n_years) - 1
lvmh_cagr = (data["LVMH_norm"].iloc[-1])**(1/n_years) - 1
portfolio_cagr = (data["Portfolio"].iloc[-1])**(1/n_years) - 1

print("CAGR Tesla :", tesla_cagr)
print("CAGR LVMH :", lvmh_cagr)
print("CAGR Portfolio :", portfolio_cagr)


# In[13]:


import yfinance as yf
import matplotlib.pyplot as plt

tesla = yf.download("TSLA", start="2020-01-01", end="2025-01-01")
lvmh = yf.download("MC.PA", start="2020-01-01", end="2025-01-01")
sp500 = yf.download("^GSPC", start="2020-01-01", end="2025-01-01")


data = tesla[["Close"]].copy()
data.columns = ["Tesla"]

data["LVMH"] = lvmh["Close"]

data["SP500"] = sp500["Close"]



data["Tesla_norm"] = data["Tesla"] / data["Tesla"].iloc[0]
data["LVMH_norm"] = data["LVMH"] / data["LVMH"].iloc[0]
data["SP500_norm"] = data["SP500"] / data["SP500"].iloc[0]


data["Portfolio"] = (
    0.5 * data["Tesla_norm"] +
    0.5 * data["LVMH_norm"]
)

plt.figure(figsize=(12,6))

plt.plot(data["Tesla_norm"], label="Tesla")
plt.plot(data["LVMH_norm"], label="LVMH")
plt.plot(data["SP500_norm"], label="S&P500")
plt.plot(data["Portfolio"], label="Portfolio 50/50", linewidth=3)

plt.title("Tesla vs LVMH vs S&P500 vs Portfolio")
plt.legend()

plt.show()


print("📊 Performance finale :")
print("Tesla :", data["Tesla_norm"].iloc[-1] - 1)
print("LVMH :", data["LVMH_norm"].iloc[-1] - 1)
print("S&P500 :", data["SP500_norm"].iloc[-1] - 1)
print("Portfolio :", data["Portfolio"].iloc[-1] - 1)


# In[14]:


returns = data[["Tesla", "LVMH", "SP500"]].pct_change().dropna()

print(returns.head())

plt.figure(figsize=(12,6))

plt.hist(returns["Tesla"], bins=50, alpha=0.5, label="Tesla")
plt.hist(returns["LVMH"], bins=50, alpha=0.5, label="LVMH")

plt.legend()
plt.title("Distribution des rendements quotidiens")

plt.show()

vol_tesla = returns["Tesla"].std() * np.sqrt(252)
vol_lvmh = returns["LVMH"].std() * np.sqrt(252)

print("Volatilité Tesla :", vol_tesla)
print("Volatilité LVMH :", vol_lvmh)

risk_free_rate = 0.02

tesla_return = returns["Tesla"].mean() * 252
lvmh_return = returns["LVMH"].mean() * 252

tesla_sharpe = (tesla_return - risk_free_rate) / vol_tesla
lvmh_sharpe = (lvmh_return - risk_free_rate) / vol_lvmh

print("Sharpe Tesla :", tesla_sharpe)
print("Sharpe LVMH :", lvmh_sharpe)

correlation = returns.corr()

print(correlation)

sns.heatmap(correlation, annot=True, cmap="coolwarm")

plt.title("Matrice de corrélation")

plt.show()


rolling_max = data["Portfolio"].cummax()


drawdown = (data["Portfolio"] - rolling_max) / rolling_max


plt.figure(figsize=(12,6))

plt.plot(drawdown, color="red", linewidth=2)

plt.title("Drawdown du portefeuille")
plt.ylabel("Drawdown")
plt.xlabel("Date")

plt.show()


# In[ ]:




