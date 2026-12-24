# Predicting Used BMW Auction Prices with LASSO

Final project for **MA 575 Linear Models** at Boston University (Fall 2026).
Team: Karl Alfred Boma, Yuduo Chen, Shreya Ghosh, Sanya Sajin.

We predict the auction price of used BMW 520s from age, mileage, engine power and other recorded
features. Variables are selected with a **LASSO written from scratch in R** (coordinate descent, checked
against `glmnet`), and the selected terms are refit as an interpretable log-linear regression.

📄 **[Full report (PDF)](report.pdf)**

## Results

All models were fit on the 320 training cars only and scored on 313 held-out validation cars:

| Model | RMSE | MAE |
|---|---|---|
| **Final model** (LASSO-selected, OLS refit) | **$2,109** | **$1,535** |
| Baseline: age, age², mileage, engine power | $2,398 | $1,849 |
| Predicting the training mean | $4,599 | $3,377 |

* Validation RMSE is **12% lower** than the baseline, and MAE is 17% lower.
* Validation RMSE ($2,109) is close to the cross-validated estimate on the training set ($2,236), so the
  model did not overfit.
* Holding the other terms fixed, **every 10,000 extra miles lowers the expected price by about 1.5%**.
  Sedans sell for about 12.6% more than other body styles, and each extra 10 units of engine power adds about 5.1%.

<img src="figures/observed_vs_predicted.png" width="420" alt="Observed vs. predicted sale price for the 313 validation cars">

## Method

1. **Data:** the BMW 2018 b2b auction dataset (4,843 used BMWs), restricted to the model 520: 633 cars,
   already split into 320 training and 313 validation cars.
2. **Features:** age on January 1, 2018 (with a squared term, because the age–price curve bends), mileage
   and engine power, indicator variables for paint colour, fuel and body style, and 8 anonymized equipment flags.
   That gives 21 candidate terms. The response is log price.
3. **LASSO from scratch:** coordinate descent on standardized predictors, with an unpenalized intercept
   (`lasso_path()` in [`analysis.R`](analysis.R)). The penalty λ is chosen with the one-standard-error rule,
   which kept 7 terms: age, age², mileage, engine power, petrol, sedan and feature 8.
4. **Nested cross-validation:** 10 outer folds compare the baseline, the LASSO fit and an OLS refit on the
   LASSO terms. Within each outer fold, 5 inner folds tune λ, so the held-out cars never influence tuning.
   The OLS refit had the lowest error (CV RMSE $2,236, against $2,322 for the LASSO fit and $2,581 for the
   baseline), so it is the final model.
5. **Back to dollars:** predicted log prices are exponentiated and multiplied by Duan's smearing factor.

## Limitations

* Only 320 training cars, and only 5 of them run on petrol, so the petrol coefficient is uncertain.
* The residuals show non-constant variance: errors grow with price (MAE of $1,923 for the most expensive
  third of cars, against $1,306 for the cheapest third). Weighted least squares could address this.
* The data covers a single BMW model at a single auction, and feature 8 is anonymized, which limits
  interpretation.

## Reproduce

Requires R (tested with 4.5) and the packages `car` and `glmnet`.

```sh
Rscript analysis.R       # all tables, figures and results in the report
Rscript check_glmnet.R   # checks the from-scratch LASSO against glmnet (agrees to about 4e-8)
```

Run both from the repository root. `analysis.R` saves its figures to `figures/`.

## Files

| Path | Contents |
|---|---|
| `analysis.R` | Full analysis: data preparation, exploratory plots, LASSO, nested CV, final model, validation |
| `check_glmnet.R` | Compares the from-scratch LASSO path with `glmnet` over all 121 λ values |
| `report.pdf` | The final report |
| `data/BMWpricing_updated.csv` | The BMW auction dataset |
| `figures/` | Diagnostic plots and the observed vs. predicted plot |
