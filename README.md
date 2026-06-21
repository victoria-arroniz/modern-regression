# Car-Sharing Trip Duration — Modern Regression Analysis

Variable selection and regression modelling for predicting trip duration in a car-sharing dataset, combining F-tests, AIC-based search and 10-fold cross-validation to select a final interpretable model.

## Context

MSc in Statistics & Data Science, University College Dublin — Modern Regression module. Analysis of 500 car-sharing trips with 8 predictors; the goal is to build a reliable linear regression model for `trip_duration` (minutes).

## What it does

### Part 1 — Exploratory Data Analysis

- Scatter plots of continuous predictors (`distance`, `age`, `start_hour`, `traffic_level`) vs `trip_duration`; boxplots for categorical predictors (`membership_type`, `day_of_week`, `weather`, `trip_type`)
- Correlation matrix; identification of multicollinearity candidates

### Part 2 — Variable Selection

Three complementary selection strategies applied to the same training data:

1. **F-tests for nested models** — sequential removal of predictors; F-statistic for each term
2. **AIC-based stepwise selection** — forward/backward search; model with lowest AIC selected
3. **10-fold cross-validation (from scratch)** — custom `cv_rmse()` implementation; RMSE compared across candidate models

All three methods converge on the same set of predictors, providing strong evidence for the selected model.

### Part 3 — Model Fit & Interpretation

- Fitted equation with coefficient interpretation for both continuous and categorical predictors
- Residual diagnostics: normality (Q-Q plot, Shapiro-Wilk), homoscedasticity (Breusch-Pagan), autocorrelation (Durbin-Watson)

### Part 4 — Interaction Exploration

- Candidate interactions identified from EDA and domain reasoning
- F-tests for interaction terms; `traffic_level:start_hour` selected as statistically significant negative interaction

### Part 5 — Prediction

- Point prediction and 95% prediction interval for a new observation using the final interaction model
- Theoretical derivation of the prediction interval alongside `predict()` validation

## Tech stack

| Layer | Tools |
|---|---|
| Language | R (Quarto document) |
| Modelling | `lm()` (base R) |
| Model selection | `stepAIC()`, custom 10-fold CV |
| Diagnostics | `lmtest` (Breusch-Pagan, Durbin-Watson) |
| Visualisation | `ggplot2`, `gridExtra` |

## Key results

- **Distance** is the dominant predictor of trip duration (β ≈ 0.79 min/km)
- **VIP membership** significantly reduces duration (−2.65 min vs Basic), likely due to route optimisation
- **Significant negative interaction** between `traffic_level` and `start_hour`: high traffic has less impact at peak hours when users likely account for it in trip planning
- 10-fold CV RMSE: 3.035 (AIC model) vs 3.039 (model without distance) — AIC model selected

## Data

`data/car_sharing.csv` — 500 simulated car-sharing trips, 8 predictors, 1 continuous response. No PII.
