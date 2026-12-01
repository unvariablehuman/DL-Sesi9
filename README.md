# Daily PM2.5 Forecasting in Jakarta with LSTM

**Sabrina Arfanindia Devi** — 2802448755 </br>
Deep Learning, GSLC Session 9: RNN and LSTM Practice

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/unvariablehuman/DL-Sesi9/blob/main/prediksi_PM25_Jakarta.ipynb)

---

## 1. Introduction

Air pollution is a recurring public health issue in Jakarta. Fine particulate matter (PM2.5) is particularly harmful because the particles are small enough to enter the lungs and bloodstream. Daily PM2.5 levels in the city frequently exceed the World Health Organization (WHO) guideline, especially during the dry season.

Air quality is a time series: today's pollution level depends on what happened in previous days, together with weather conditions such as wind and rain that either disperse or trap pollutants. This makes it a suitable problem for Recurrent Neural Networks. In this project, a Long Short-Term Memory (LSTM) network is used because its gating mechanism allows it to retain relevant information across a sequence of past days while being less affected by the vanishing gradient problem than a simple RNN.

The goal is to forecast the next day's average PM2.5 concentration in Jakarta and to evaluate whether an LSTM provides a real improvement over simple baseline forecasts. Such a forecast could support an early warning system for vulnerable groups such as children, the elderly, and people with respiratory conditions.

---

## 2. Case Description

### 2.1 Problem Statement

Given the air pollution and weather conditions of the past 14 days, can an LSTM predict the average PM2.5 concentration in Jakarta for the next day more accurately than simple baseline methods? Does adding weather information improve the prediction compared to using PM2.5 history alone?

### 2.2 Task Formulation

| Item | Description |
|---|---|
| Task type | Time series regression, one-step-ahead (next day) |
| Input | Daily values of the previous 14 days |
| Output | Average PM2.5 concentration of the next day (µg/m³) |
| Location | Central Jakarta (−6.2088, 106.8456) |

### 2.3 Experimental Scenarios

Three LSTM scenarios share the same architecture but use different inputs:

| Scenario | Input features |
|---|---|
| LSTM univariate | PM2.5 only |
| LSTM multivariate | PM2.5, CO, NO₂, weather variables, and calendar features |
| LSTM multivariate without calendar | Same as above, without calendar features |

Two baselines are used for comparison:

- **Persistence:** tomorrow's PM2.5 equals today's PM2.5.
- **7-day average:** tomorrow's PM2.5 equals the average of the last 7 days.

### 2.4 Evaluation Approach

- Chronological split into training (70%), validation (15%), and test (15%) sets, with no shuffling across splits.
- Regression metrics: MAE, RMSE, MAPE, and R².
- Model selection based on the validation set. The test set is used only for the final report.
- Each scenario is trained with 3 random seeds, and the final prediction is the average of the three (ensemble).
- An additional classification view: how well the forecast identifies "high pollution days".

---

## 3. Data Description

### 3.1 Data Source

Data is retrieved directly from [Open-Meteo](https://open-meteo.com/) through its public APIs, without an API key.

| Source | Variables | Notes |
|---|---|---|
| [Air Quality API](https://open-meteo.com/en/docs/air-quality-api) | PM2.5, PM10, carbon monoxide (CO), nitrogen dioxide (NO₂) | CAMS global model, ±45 km resolution |
| [Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | Temperature, relative humidity, precipitation, wind speed, wind direction, surface pressure | ERA5 reanalysis |

- Period: 1 August 2022 – 26 November 2026
- Raw data: 37,896 hourly records

### 3.2 Variables

| Variable | Unit | Description |
|---|---|---|
| `pm2_5` | µg/m³ | Fine particulate matter (target) |
| `pm10` | µg/m³ | Coarse particulate matter |
| `co` | µg/m³ | Carbon monoxide |
| `no2` | µg/m³ | Nitrogen dioxide |
| `temp` | °C | Air temperature at 2 m |
| `rh` | % | Relative humidity at 2 m |
| `rain` | mm | Precipitation |
| `wind_speed` | km/h | Wind speed at 10 m |
| `wind_dir` | ° | Wind direction at 10 m |
| `pressure` | hPa | Surface pressure |

### 3.3 Data Quality Check

| Check | Result |
|---|---|
| Missing values | 79 hours (0.21%) in pollutant columns, all at the beginning of the data |
| Duplicate timestamps | None |
| Missing hours in the time sequence | None |
| Physically impossible values | 19 hours with PM2.5 > PM10 (model artifact) |
| Anomalous days | 14–15 December 2022: PM2.5 ≈ 0.7 µg/m³ (surrounding median ≈ 40) and NO₂ = 0 |

### 3.4 Preprocessing

1. Reindex to a complete hourly sequence and replace physically impossible values with NaN.
2. Fill short gaps (≤ 6 hours) using time-based linear interpolation.
3. Aggregate to daily values. A day is kept only if at least 18 of 24 hours are available. Precipitation is summed, wind direction is averaged as a vector (sin/cos), and other variables are averaged.
4. Treat the two anomalous days as missing and interpolate them from neighboring days.
5. Apply a log transform only to columns with skewness > 0.75 in the training set: CO, NO₂, precipitation, and wind speed.
6. Add cyclic calendar features (sine/cosine of day of year) and a weekend flag.
7. Drop PM10 because it is almost identical to PM2.5.
8. Standardize all features using a scaler fitted on the training set only.

The final dataset contains **1,575 daily records** (5 August 2022 – 26 November 2026).

### 3.5 Exploratory Data Analysis

- The average daily PM2.5 is **67.7 µg/m³**. **99.1%** of days exceed the WHO 24-hour guideline (15 µg/m³), and **70.1%** of days exceed 55.4 µg/m³.
- Correlation with next-day PM2.5:

| Variable | Correlation |
|---|---|
| PM2.5 (today) | 0.824 |
| Wind speed | −0.584 |
| Wind direction (east–west component) | 0.582 |
| NO₂ | 0.519 |
| Temperature | 0.433 |
| Precipitation | −0.267 |

- Stronger wind is associated with lower PM2.5, while the effect of rain is weaker than expected.
- PM2.5 autocorrelation is 0.824 at lag 1, 0.494 at lag 7, and 0.356 at lag 30.
- The monthly pattern of PM2.5 differs from year to year, which later explains why calendar features did not help.

### 3.6 Data Split

| Split | Period | Days |
|---|---|---|
| Training | 5 Aug 2022 – 10 Aug 2025 | 1,102 |
| Validation | 11 Aug 2025 – 3 Apr 2026 | 236 |
| Test | 4 Apr 2026 – 26 Nov 2026 | 237 |

Each sample uses a 14-day window as input. Validation and test windows may use the last days of the previous split as context, so no target day is lost.

---

## 4. Performance Analysis

### 4.1 Model Configuration

| Component | Setting |
|---|---|
| Architecture | LSTM (64 units) → Dropout (0.2) → Dense (32, ReLU) → Dense (1) |
| Input window | 14 days |
| Loss / optimizer | Mean Squared Error / Adam (learning rate 0.001) |
| Training | Up to 200 epochs, batch size 32 |
| Callbacks | EarlyStopping (patience 15), ReduceLROnPlateau (factor 0.5, patience 6) |
| Seeds | 1, 2, 3 (ensemble average) |

### 4.2 Validation Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Persistence | 11.93 | 15.84 | 0.664 |
| 7-day average | 16.24 | 19.94 | 0.468 |
| LSTM univariate | 11.53 | 14.85 | 0.705 |
| LSTM multivariate | 11.48 | 14.80 | 0.707 |
| LSTM multivariate without calendar | **11.00** | **13.91** | **0.741** |

Based on the validation set, **LSTM multivariate without calendar** is selected as the final model.

### 4.3 Test Results

| Model | MAE | RMSE | MAPE (%) | R² |
|---|---|---|---|---|
| Persistence | 11.38 | 13.87 | 14.03 | 0.338 |
| 7-day average | 12.00 | 14.60 | 15.31 | 0.268 |
| LSTM univariate | **10.41** | **12.78** | **12.76** | **0.438** |
| LSTM multivariate | 12.60 | 15.66 | 15.59 | 0.157 |
| LSTM multivariate without calendar | 12.19 | 14.95 | 15.06 | 0.231 |

MAE and RMSE are in µg/m³.
![Actual vs predicted PM2.5 on the test set](Images%20Sample/Test%20Result.png)

The univariate LSTM stays closest to the diagonal line. Both multivariate models compress their predictions into a narrower range (about 70–105 µg/m³), overestimating clean days and underestimating highly polluted days. All models underestimate days above 120 µg/m³.

**Variation across seeds (test MAE):**

| Model | Seed 1 | Seed 2 | Seed 3 | Mean ± std |
|---|---|---|---|---|
| LSTM univariate | 10.37 | 10.36 | 10.58 | 10.43 ± 0.12 |
| LSTM multivariate | 12.84 | 12.62 | 13.31 | 12.92 ± 0.35 |
| LSTM multivariate without calendar | 13.46 | 11.30 | 13.93 | 12.90 ± 1.40 |

### 4.4 High Pollution Day Detection

A day is labeled "high pollution" if PM2.5 exceeds the 75th percentile of the training data (**79.9 µg/m³**). In the test set, 148 of 237 days (62.4%) fall into this category.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Always predict "high" (reference) | 0.624 | 0.624 | 1.000 | 0.769 |
| Persistence | 0.734 | 0.789 | 0.784 | 0.786 |
| 7-day average | 0.675 | 0.713 | 0.804 | 0.756 |
| LSTM univariate | 0.722 | 0.789 | 0.757 | 0.772 |
| LSTM multivariate | 0.705 | 0.729 | 0.838 | 0.780 |
| LSTM multivariate without calendar | 0.726 | 0.743 | 0.858 | 0.796 |

### 4.5 Error Analysis (Selected Model)

- MAE on days with a change of more than 20 µg/m³ from the previous day (34 days): **18.94**, compared to **11.06** on other days.
- The largest errors occur during the pollution spike in mid-October 2026. For example, on 13 October 2026 the actual value was 137.7 µg/m³, but the forecast was 90.4 µg/m³.
- The model also overestimates some cleaner days, such as 9 July 2026 (actual 66.1, forecast 99.2).

### 4.6 Feature Importance

Permutation importance measures how much the test MAE increases when one feature is randomly shuffled.

| Feature | Multivariate | Multivariate without calendar |
|---|---|---|
| PM2.5 | 1.830 | 1.712 |
| Pressure | 0.513 | 1.025 |
| Precipitation | 0.566 | −0.145 |
| Wind direction (east–west) | 0.158 | 0.494 |
| NO₂ | 0.156 | 0.367 |
| Wind speed | 0.295 | 0.266 |
| Day of year (cos) | −0.261 | – |

PM2.5 history is the most important feature in both models. A negative value means the model performs better when the feature is shuffled, which indicates that the feature (for example, day-of-year cosine) adds noise rather than useful information.

### 4.7 Discussion

1. **LSTM univariate performs best on the test set.** Its MAE (10.41 µg/m³) is about 8.5% lower than persistence (11.38), with R² of 0.438 compared to 0.338. It is also the most stable model across seeds.
2. **Validation and test results do not agree.** The model selected by validation (multivariate without calendar) ranks behind the univariate model on the test set and varies considerably across seeds (MAE 11.30–13.93). Models with more features appear to learn patterns that do not repeat in later periods.
3. **The test period is harder to predict.** R² of the persistence baseline drops from 0.664 on validation to 0.338 on test, indicating that pollution behavior from April to November 2026 differs from earlier periods.
4. **Calendar features do not help.** Three years of training data cover only about three seasonal cycles, and the monthly pattern is not consistent across years.
5. **The model struggles with sudden changes.** Errors on spike days are almost twice as large as on normal days, and extreme peaks are consistently underestimated.
6. **As an early warning system, the improvement is limited.** The best F1 score (0.796) is only slightly higher than the 0.769 achieved by always predicting "high".

### 4.8 Conclusion

LSTM can be applied to forecast next-day PM2.5 in Jakarta and improves on the persistence baseline, with the univariate model achieving the best test performance (MAE 10.41 µg/m³). However, adding weather and calendar features did not lead to better generalization in this case, and the models remain weak at predicting sudden pollution spikes. Possible improvements include using a longer history, adding emission-related data such as traffic or fire activity, using station-based measurements, and evaluating with walk-forward validation.

### 4.9 Limitations

- PM2.5 data comes from the CAMS model (±45 km resolution), not from monitoring stations, and contains some artifacts.
- The data history covers only about three seasonal cycles.
- Features are limited to pollutants and weather.
- ERA5 weather data is delayed by about 5 days, so the notebook cannot yet be used for real-time daily forecasting.
- The evaluation uses one location and one chronological split.

---

## 5. Coding

### 5.1 Repository Structure

```
DL-Sesi9/
├── prediksi_PM25_Jakarta.ipynb   # main notebook (data, preprocessing, EDA, models, evaluation)
└── README.md                     # project documentation
```

### 5.2 How to Run

1. Click the **Open in Colab** button at the top of this page.
2. Select **Runtime → Run all**. A CPU runtime is sufficient.
3. Data is downloaded automatically from Open-Meteo, so results may differ slightly if the notebook is run on a different day.

**Libraries:** TensorFlow/Keras, pandas, NumPy, scikit-learn, SciPy, Matplotlib, requests

### 5.3 Notebook Workflow

| Step | Notebook section | Description |
|---|---|---|
| 1 | Ambil data | Retrieve hourly air quality and weather data from Open-Meteo |
| 2 | Cek kualitas data | Missing values, duplicates, gaps, invalid values, outliers |
| 3 | Preprocessing | Interpolation, daily aggregation, anomaly handling |
| 4 | EDA | Trends, seasonal patterns, distributions, correlations, autocorrelation |
| 5 | Feature engineering | Log transform, calendar features, data split, scaling, windowing |
| 6 | Model | Build and train three LSTM scenarios with 3 seeds each |
| 7 | Evaluasi | Compare with baselines on validation and test sets |
| 8 | Analisis error | Error over time, spike days, permutation importance |

### 5.4 Key Code

**Data retrieval**

```python
def ambil(url, variabel):
    params = {"latitude": LAT, "longitude": LON, "hourly": ",".join(variabel),
              "start_date": START, "end_date": END, "timezone": "Asia/Jakarta"}
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    h = pd.DataFrame(r.json()["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    return h.set_index("time")
```

**Daily aggregation with a minimum of 18 valid hours**

```python
daily = df_h.resample("D").agg(agg)
jam_valid = df_h["pm2_5"].resample("D").count()
daily.loc[jam_valid < 18, :] = np.nan
```

**Sliding window (14 days → next day)**

```python
def buat_window(cols, start, end):
    X, y, idx = [], [], []
    for t in range(max(start, WINDOW), end):
        X.append(X_all[t - WINDOW:t, cols])
        y.append(y_all[t])
        idx.append(t)
    return np.array(X), np.array(y), np.array(idx)
```

**LSTM model**

```python
def build(n_feat):
    m = keras.Sequential([
        keras.Input(shape=(WINDOW, n_feat)),
        layers.LSTM(64),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(1),
    ])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return m
```

**Training with early stopping**

```python
m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=200, batch_size=32,
      callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=15,
                                               restore_best_weights=True),
                 keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                   patience=6, min_lr=1e-5)])
```

---
