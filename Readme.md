# Take-Two Interactive (TTWO) — End-to-End Time-Series Forecasting

An educational time-series forecasting pipeline evaluating classical statistical models, gradient-boosted trees, and deep learning architectures for predicting next-trading-session closing prices of Take-Two Interactive Software, Inc. (`TTWO`), alongside an exploratory 21-trading-session direct multi-horizon forecast.

> **Disclaimer:** This repository is strictly for educational and portfolio demonstration purposes. Financial time-series data is inherently noisy and non-stationary; model outputs do not constitute financial or investment advice.

---

## 1. Dataset & Chronological Partitioning

* **Source:** Historical daily OHLCV data (`stock.csv`, Yahoo Finance)
* **Raw Records:** 2,239 trading sessions spanning **2018-01-02 to 2026-11-27**
* **Data Quality:** Zero missing values, non-positive prices, or invalid OHLC bounds (`high >= max(open, close)` and `low <= min(open, close)`).
* **Engineered Dataset:** 2,189 usable rows after dropping initial rolling-window warm-up rows and the final row lacking a next-day target.

To prevent temporal data leakage, splits were partitioned strictly on `target_date` (the date of the predicted close) rather than the feature row date:

| Partition | Samples | Target Date Range | Share |
| :--- | :--- | :--- | :--- |
| **Train** | 1,533 | 2018-03-15 to 2024-04-17 | ~70% |
| **Validation** | 328 | 2024-04-18 to 2025-08-08 | ~15% |
| **Holdout Test** | 328 | 2025-08-11 to 2026-11-27 | ~15% |

---

## 2. Feature Engineering

A total of **53 backward-looking features** were constructed using only information available at market close on day $t$ to predict day $t+1$:

* **Price & Intraday Dynamics:** Raw OHLCV, daily percentage return, absolute price change, high-low spread (`high - low`), range percentage, and open-to-close return.
* **Lag Features:** Close price, daily return, and trading volume lagged by `1, 2, 3, 5, 10, 20` sessions.
* **Trend & Moving Averages:** Simple Moving Averages (`SMA` 5, 10, 20, 50), relative price-to-SMA ratios, and Exponential Moving Averages (`EMA` 12, 26).
* **Momentum & Volatility:** MACD (12/26/9 signal and histogram), Wilder's RSI (14-period), rolling return volatility (`5, 10, 20` days), rolling volume averages, and 20-day Bollinger Bands (upper, lower, and normalized band width).
* **Calendar Encodings:** Day of week and month.

---

## 3. Model Benchmarking & Validation Results

Six modeling approaches were benchmarked against the **Persistence Baseline** ($\hat{y}_{t+1} = y_t$), which assumes tomorrow's closing price equals today's closing price.

### Validation Set Performance (2024-04-18 to 2025-08-08)

| Rank | Model | MAE (USD) | RMSE (USD) | MAPE (%) | $R^2$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **Persistence Baseline** | **2.2406** | 3.4161 | **1.1909%** | 0.9889 |
| **2** | **ARIMA(5,1,0)** *(rolling 1-step)* | 2.2428 | **3.4021** | 1.1917% | **0.9890** |
| **3** | **Random Forest** | 8.4866 | 13.9967 | 3.9115% | 0.8137 |
| **4** | **LightGBM** | 8.5858 | 14.1255 | 3.9511% | 0.8103 |
| **5** | **XGBoost** | 8.6440 | 14.0507 | 3.9916% | 0.8123 |
| **6** | **LSTM** *(30-day lookback)* | 17.2004 | 21.3021 | 8.4545% | 0.5686 |

### Key Analytical Takeaways

1. **Random-Walk Dominance & Tree Extrapolation Limits:** Tree-based models (Random Forest, LightGBM, XGBoost) suffered significant degradation on validation (`MAE ~$8.49–$8.64` vs. `$2.24` baseline). Because decision trees cannot extrapolate beyond the maximum target values observed in the training set (which capped out prior to TTWO's 2024–2026 rally toward ~$262), predictions plateaued during upward breakouts.
2. **Feature Importance Concentration:** In the Random Forest diagnostic, `close` (`68.7%`), `low` (`12.3%`), and `high` (`11.6%`) accounted for over 92% of split importance, confirming that short-term price level dominates predictive signal over technical oscillators.
3. **Expanding-Window Cross-Validation:** 5-fold `TimeSeriesSplit` inside the training partition yielded a mean CV MAE of `$8.41` (RMSE `$10.69`), driven heavily by a structural regime shift in Fold 2 (`MAE $31.03`) compared to calmer regimes (`MAE $2.00–$3.56`).
4. **Error vs. Volatility Diagnostic:** Pearson correlation between validation absolute error and 5-day rolling volatility was weak (`r = 0.0688`), indicating errors stem primarily from directional regime drift and sudden price gaps rather than sustained local variance.

---

## 4. Holdout Test Evaluation

Following the pre-registered selection rule (lowest validation MAE), the **Persistence Baseline** was selected as the winning model and evaluated once on the untouched holdout test set (**2025-08-11 to 2026-11-27**, 328 sessions):

| Model | Test MAE (USD) | Test RMSE (USD) | Test MAPE (%) | Test $R^2$ |
| :--- | :--- | :--- | :--- | :--- |
| **Persistence Baseline** | **3.4682** | **4.8512** | **1.5424%** | **0.9399** |

Higher absolute errors in the test period reflect both TTWO's higher nominal share price (~$200–$230+) and heightened late-2026 volatility (e.g., single-session swings exceeding $10–$14 in November 2026).

---

## 5. Exploratory 21-Trading-Session Multi-Horizon Forecast

Because future intraday features (`open`, `high`, `low`, `volume`) are unknown beyond $t$, a separate **Direct Multi-Output Random Forest** (`n_estimators=300, max_depth=12`) was trained on sliding 60-day closing-price windows to predict all 21 future closes simultaneously without recursive error compounding.

* **Limitation Observed:** Trained strictly on pre-validation data (`<= 2024-04-17`), the multi-output tree model exhibited downward mean-reversion bias when fed late-2026 prices (~$210–$230), projecting a gradual decline from `$197.79` (Session 1) to `$169.48` (Session 21)—an average gap of **13.57%** below the final 10 observed sessions (`$216.78` mean actual vs. `$190.89` mean predicted).
* **Next Step for Productionization:** Predict log-returns or price differences ($\Delta y_{t+h}$) rather than raw price levels so tree-based and neural architectures remain scale-invariant across new all-time highs.

---

## 6. Repository Artifacts & Reproducibility

Running the notebook exports the following deliverables:

* `TTWO_validation_model_comparison.csv` — Full validation metrics across all 6 candidate models.
* `TTWO_final_test_metrics.csv` — Holdout test metrics for the selected model.
* `TTWO_final_test_predictions.csv` — Session-by-session actual vs. predicted prices and absolute errors on the test set.
* `TTWO_21_session_forecast.csv` — Exploratory 21-session forecast trajectory.
* `TTWO_21_session_direct_model.joblib` — Serialized multi-horizon Random Forest artifact (`SEED = 42`).

### Requirements

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm statsmodels tensorflow joblib