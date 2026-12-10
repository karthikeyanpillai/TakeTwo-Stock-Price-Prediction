# TakeTwo-Stock-Price-Prediction
End-to-end Take-Two Interactive (TTWO) stock price forecasting project using Python. Covers exploratory data analysis, time-series analysis, feature engineering, technical indicators, volatility analysis, feature selection, and chronological model validation to predict future stock prices.
# Take-Two Interactive (TTWO) Stock Price Prediction

## Project Overview

This project focuses on analyzing historical stock market data of **Take-Two Interactive (TTWO)** and developing a time-series forecasting workflow to predict future stock prices, with an eventual objective of forecasting approximately one month (21 trading sessions) ahead.

The project follows a structured Data Science workflow, starting with exploratory data analysis and progressing through data preprocessing, feature engineering, feature selection, and time-series model validation.

## Key Activities

- **Exploratory Data Analysis (EDA):** Examining historical stock prices, trading volume, statistical distributions, and correlations.
- **Time-Series Analysis:** Analyzing daily returns, monthly and yearly performance, and historical price movements.
- **Volatility Analysis:** Calculating rolling volatility, skewness, and kurtosis to understand market behavior.
- **Technical Indicators:** Engineering 20-day, 50-day, and 100-day Simple Moving Averages.
- **Feature Engineering:** Preparing predictive variables and the next-day closing price target.
- **Feature Selection:** Applying Random Forest feature importance, permutation importance, and Variance Inflation Factor (VIF).
- **Time-Series Validation:** Using chronological train-validation-test splits and TimeSeriesSplit cross-validation to avoid data leakage.

## Technologies Used

Python | Pandas | NumPy | Matplotlib | Seaborn | Scikit-learn | Statsmodels

## Project Objective

Build a reliable forecasting model that uses historical market information to predict the next trading day's closing price and progressively extend the forecasting approach to a 21-trading-session horizon.

**Note:** This is an educational and analytical stock forecasting project, not financial advice or a stock investment recommendation.
