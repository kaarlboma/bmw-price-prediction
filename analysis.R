# Sections III and IV
BMW <- read.csv("data/BMWpricing_updated.csv", header = TRUE, dec = ".")
dim(BMW)
colSums(is.na(BMW))
sum(duplicated(BMW))
sum(is.na(as.Date(BMW$registration_date, format = "%m/%d/%Y")))
sum(is.na(as.Date(BMW$sold_at, format = "%m/%d/%Y")))
BMW[BMW$mileage < 0 | BMW$engine_power <= 0, ]
head(sort(table(BMW$model_key), decreasing = TRUE))

# We keep the BMW 520 cars. The obs_type column splits them into 320 training
# cars and 313 validation cars.
bmw520 <- subset(BMW, model_key == "520")
table(bmw520$obs_type)

# We build the predictors. Age is measured on January 1, 2018. Age, mileage
# and power are centered at 5 years, 150,000 and 130. Rare colors and body
# styles share an "other" category, and black, diesel and estate are the
# reference levels. The eight equipment flags are converted to 0 and 1.
make_predictors <- function(data) {
  registration <- as.Date(data$registration_date, "%m/%d/%Y")
  data$age_years <- as.numeric(as.Date("2018-01-01") - registration) / 365
  data$age_c <- data$age_years - 5
  data$age_sq <- data$age_c^2
  data$mileage_c <- (data$mileage - 150000) / 10000
  data$power_c <- (data$engine_power - 130) / 10
  colors <- c("blue", "brown", "grey", "silver", "white")
  for (color in colors) {
    data[[paste0("color_", color)]] <- as.integer(data$paint_color == color)
  }
  data$color_other <- as.integer(!data$paint_color %in% c("black", colors))
  data$fuel_petrol <- as.integer(data$fuel == "petrol")
  data$body_sedan <- as.integer(data$car_type == "sedan")
  data$body_other <- as.integer(!data$car_type %in% c("estate", "sedan"))
  for (feature in paste0("feature_", 1:8)) {
    data[[feature]] <- as.integer(data[[feature]])
  }
  data
}

# We list the four baseline terms and all 21 candidate terms for LASSO.
baseline_terms <- c("age_c", "age_sq", "mileage_c", "power_c")
candidate_terms <- c(baseline_terms, "color_blue", "color_brown", "color_grey",
                     "color_silver", "color_white", "color_other",
                     "fuel_petrol", "body_sedan", "body_other",
                     paste0("feature_", 1:8))
train520 <- make_predictors(subset(bmw520, obs_type == "Training"))
stopifnot(nrow(train520) == 320L, all(train520$price > 0),
          !anyNA(train520[c("price", candidate_terms)]))

# We explore the 320 training cars. The age on January 1, 2018 is called
# car_age here, and the rows are numbered from 1 so that plotted points can be
# identified.
eda <- train520[c("price", "mileage", "engine_power", "paint_color", "fuel", "car_type")]
eda$car_age <- train520$age_years
rownames(eda) <- NULL

# Table 1: summary statistics for the quantitative variables.
quantitative <- c("price", "car_age", "mileage", "engine_power")
table1 <- t(sapply(eda[quantitative], function(x)
  c(Mean = mean(x), SD = sd(x), Median = median(x), IQR = IQR(x),
    Min = min(x), Max = max(x))))
print(round(table1, 1))

# Tables 2 and 3: counts and percentages for paint color, fuel and car type.
for (variable in c("paint_color", "fuel", "car_type")) {
  print(rbind(Count = table(eda[[variable]]),
              Percent = round(100 * prop.table(table(eda[[variable]])), 1)))
}

# Figure 1: scatterplot matrix of the quantitative variables.
pairs(eda[quantitative])

# Figure 2: added variable plots for the model with the three quantitative
# predictors. The car package is needed for avPlots(). Run
# install.packages("car") once if it is missing.
three_predictors <- lm(price ~ car_age + mileage + engine_power, data = eda)
car::avPlots(three_predictors)

# Figure 3: standardized residuals of the same model against each predictor.
standardized_eda <- rstandard(three_predictors)
par(mfrow = c(1, 3))
for (variable in c("car_age", "mileage", "engine_power")) {
  plot(eda[[variable]], standardized_eda, pch = 19,
       col = adjustcolor("black", alpha.f = 0.5), xlab = variable,
       ylab = "Standardized Residuals", main = paste("Residuals vs", variable))
  abline(h = 0, lty = 2, col = "darkred")
  abline(h = c(-2, 2), lty = 3, col = "blue")
}
par(mfrow = c(1, 1))

# Figures 4 and 5: price and standardized residuals by paint color. The
# residuals in Figure 5 come from the model that also contains paint color.
with_color <- lm(price ~ car_age + mileage + engine_power + paint_color, data = eda)
par(mfrow = c(1, 2))
boxplot(price ~ paint_color, data = eda, col = "lightblue",
        main = "Price by Paint Color", xlab = "Paint Color", ylab = "Price",
        cex.axis = 0.8, cex.main = 0.9)
boxplot(rstandard(with_color) ~ eda$paint_color, col = "lightgray",
        main = "Standardized Residuals by Paint Color", xlab = "Paint Color",
        ylab = "Standardized Residuals", cex.axis = 0.8, cex.main = 0.9)
abline(h = 0, lty = 2, col = "red")
par(mfrow = c(1, 1))

# Section V
# We write LASSO by coordinate descent for RSS/(2n) + lambda * sum(|beta_j|)
# on log price. The predictors are standardized and the intercept is not
# penalized. The function returns the coefficients for every value of lambda.
lasso_path <- function(x, y, lambda) {
  center <- colMeans(x)
  centered <- sweep(x, 2, center, "-")
  scale <- sqrt(colMeans(centered^2))
  scale[scale == 0] <- 1
  z <- sweep(centered, 2, scale, "/")
  y_mean <- mean(y)
  gram <- crossprod(z) / nrow(z)
  cross <- drop(crossprod(z, y - y_mean)) / nrow(z)
  beta <- numeric(ncol(z))
  gradient <- cross
  path <- matrix(0, nrow = ncol(z), ncol = length(lambda),
                 dimnames = list(colnames(x), NULL))
  nonconstant <- which(diag(gram) > 0)
  
  for (k in seq_along(lambda)) {
    for (iteration in seq_len(10000)) {
      largest_change <- 0
      for (j in nonconstant) {
        partial <- gradient[j] + gram[j, j] * beta[j]
        updated <- sign(partial) * max(abs(partial) - lambda[k], 0) / gram[j, j]
        change <- updated - beta[j]
        if (change != 0) {
          gradient <- gradient - gram[, j] * change
          beta[j] <- updated
          largest_change <- max(largest_change, abs(change))
        }
      }
      if (largest_change < 1e-9) break
    }
    if (iteration == 10000L) stop("LASSO did not converge at lambda = ", lambda[k])
    path[, k] <- beta
  }
  
  log_fitted <- y_mean + z %*% path
  list(coefficients = path, center = center, scale = scale, intercept = y_mean,
       smear = colMeans(exp(y - log_fitted)))
}

# We turn a LASSO fit into price predictions. We exponentiate the predicted
# log price and multiply by Duan's smearing factor.
lasso_prices <- function(fit, x) {
  z <- sweep(sweep(x, 2, fit$center, "-"), 2, fit$scale, "/")
  sweep(exp(fit$intercept + z %*% fit$coefficients), 2, fit$smear, "*")
}

# We choose lambda by cross validation with the mean squared error on the
# price scale. The one standard error rule takes the largest lambda within one
# standard error of the minimum, which keeps fewer predictors. Lambda is
# ordered from largest to smallest.
choose_lambda <- function(data, fold, lambda) {
  x <- as.matrix(data[candidate_terms])
  y <- log(data$price)
  mse_by_fold <- vapply(sort(unique(fold)), function(k) {
    test <- fold == k
    fit <- lasso_path(x[!test, , drop = FALSE], y[!test], lambda)
    pred <- lasso_prices(fit, x[test, , drop = FALSE])
    colMeans((data$price[test] - pred)^2)
  }, numeric(length(lambda)))
  mse <- rowMeans(mse_by_fold)
  minimum <- which.min(mse)
  se <- sd(mse_by_fold[minimum, ]) / sqrt(ncol(mse_by_fold))
  one_se <- which(mse <= mse[minimum] + se)[1L]
  list(minimum = minimum, one_se = one_se, mse = mse, mse_by_fold = mse_by_fold)
}

# We keep the linear age term whenever its square is selected.
selected_terms <- function(path, index = 1L) {
  chosen <- rownames(path$coefficients)[abs(path$coefficients[, index]) > 1e-8]
  if ("age_sq" %in% chosen) chosen <- union("age_c", chosen)
  candidate_terms[candidate_terms %in% chosen]
}

# We refit the selected terms by ordinary least squares on log price, and we
# return predictions to dollars with the smearing factor.
fit_ols <- function(data, terms) {
  formula <- if (length(terms)) reformulate(terms, response = "log(price)") else log(price) ~ 1
  lm(formula, data = data)
}

price_predictions <- function(model, newdata) {
  exp(predict(model, newdata = newdata)) * mean(exp(residuals(model)))
}

# We use ten outer folds inside the training set. The seed makes the folds
# reproducible. Lambda is tuned over 121 values from 0.5 to 0.0001.
set.seed(575, kind = "Mersenne-Twister", normal.kind = "Inversion",
         sample.kind = "Rejection")
fold <- sample(rep(1:10, length.out = nrow(train520)))
lambda <- exp(seq(log(0.5), log(0.0001), length.out = 121))

# We compare the baseline OLS, the LASSO fit and the OLS refit on the LASSO
# terms. Inside each outer fitting set, five inner folds tune lambda, so the
# outer held-out cars never influence the tuning. The validation cars are not
# used here.
cv <- matrix(NA_real_, nrow(train520), 3L,
             dimnames = list(NULL, c("Baseline Model", "LASSO", "OLS after LASSO")))
outer_selected <- vector("list", 10)
for (k in seq_len(10)) {
  outer_test <- fold == k
  fitting <- train520[!outer_test, ]
  testing <- train520[outer_test, ]
  inner_fold <- sample(rep(1:5, length.out = nrow(fitting)))
  tuning <- choose_lambda(fitting, inner_fold, lambda)
  path <- lasso_path(as.matrix(fitting[candidate_terms]), log(fitting$price),
                     lambda[tuning$one_se])
  screened <- selected_terms(path)
  outer_selected[[k]] <- screened
  cv[outer_test, "Baseline Model"] <- price_predictions(fit_ols(fitting, baseline_terms), testing)
  cv[outer_test, "LASSO"] <- lasso_prices(path, as.matrix(testing[candidate_terms]))[, 1]
  cv[outer_test, "OLS after LASSO"] <- price_predictions(fit_ols(fitting, screened), testing)
}
cv_rmse <- sqrt(colMeans((train520$price - cv)^2))
print(cv_rmse)
print(sort(table(unlist(outer_selected)), decreasing = TRUE))

# We tune lambda on all 320 training cars, select the terms with the one
# standard error penalty and refit them by OLS. This is the final model. The
# list below gives the penalties, the selected terms, Table 4 (estimates with
# 95% confidence intervals and p values), R squared, the smearing factor and
# the percent changes quoted in Section V.
training_tuning <- choose_lambda(train520, fold, lambda)
lambda_1se <- lambda[training_tuning$one_se]
lambda_min <- lambda[training_tuning$minimum]
screening_fit <- lasso_path(as.matrix(train520[candidate_terms]), log(train520$price),
                            lambda_1se)
final_terms <- selected_terms(screening_fit)
final_model <- fit_ols(train520, final_terms)
baseline_model <- fit_ols(train520, baseline_terms)
fit_stats <- summary(final_model)
coefficient_table <- cbind(estimate = coef(final_model), confint(final_model),
                           p_value = fit_stats$coefficients[, "Pr(>|t|)"])
print(list(lambda_min = lambda_min, lambda_1se = lambda_1se,
           selected = final_terms, lasso_coefficients = screening_fit$coefficients,
           coefficients = coefficient_table, n_training = nobs(final_model),
           training_r_squared = fit_stats$r.squared,
           adjusted_r_squared = fit_stats$adj.r.squared,
           smear = mean(exp(residuals(final_model))),
           percent_per_coefficient = 100 * expm1(coef(final_model)[-1]),
           age_5_to_6_pct = 100 * expm1(sum(coef(final_model)[intersect(
             final_terms, c("age_c", "age_sq"))]))))

# We check the final model with standardized residuals.
standardized <- rstandard(final_model)
print(summary(standardized))
print(c(residual_below_minus_3 = sum(standardized < -3),
        residual_above_3 = sum(standardized > 3)))

# Figure 6: we draw the four diagnostic plots of the final model and save them
# as a figure for the report.
plot_model_diagnostics <- function(model = final_model, data = train520) {
  old <- par(mfrow = c(2, 2), mar = c(4.2, 4.35, 2.05, 0.7),
             mgp = c(2.45, 0.75, 0), las = 1)
  on.exit(par(old))
  r <- rstandard(model)
  point <- adjustcolor("#233D54", alpha.f = 0.48)
  line <- "#A44430"
  residual_plot <- function(x, label, heading) {
    plot(x, r, pch = 19, col = point, cex = 0.78, xlab = label,
         ylab = "Standardized residual", main = heading)
    abline(h = 0, lty = 2, col = "gray40")
  }
  residual_plot(fitted(model), "Fitted log sale price", "A. Residuals vs. fitted values")
  qqnorm(r, pch = 19, col = point, cex = 0.78,
         ylab = "Standardized residual", main = "B. Normal Q-Q plot")
  qqline(r, col = line, lwd = 2)
  hist(r, breaks = seq(floor(min(r)), ceiling(max(r)), by = 0.5),
       col = "#B4C9D8", border = "white", xlab = "Standardized residual",
       main = "C. Residual histogram")
  residual_plot(data$age_years, "Age on January 1, 2018 (years)",
                "D. Residuals vs. age")
}
plot_model_diagnostics()
png("figures/diagnostics.png", width = 8, height = 5.9, units = "in", res = 300)
plot_model_diagnostics()
dev.off()

# Section VI
# We apply the final model, fitted on the training cars only, to the validation
# cars. The same smearing factor from the training residuals is used for every
# car. The baseline model and the training mean are kept for comparison.
validation520 <- make_predictors(subset(bmw520, obs_type == "Validation"))
stopifnot(nrow(validation520) == 313L, !anyNA(validation520[c("price", final_terms)]))
validation520$predicted_price <- price_predictions(final_model, validation520)
validation520$baseline_prediction <- price_predictions(baseline_model, validation520)
validation520$mean_price_prediction <- mean(train520$price)

# We compare the training and validation cars with simple summaries.
split_summary <- function(data) {
  c(n = nrow(data), median_price = median(data$price),
    median_age = median(data$age_years),
    median_mileage = median(data$mileage),
    median_power = median(data$engine_power),
    sedan_count = sum(data$body_sedan), sedan_share = mean(data$body_sedan))
}
print(rbind(Training = split_summary(train520), Validation = split_summary(validation520)))

# Table 5: we compute the validation MSE, RMSE and MAE on the original price
# scale.
validation_metrics <- function(observed, predicted) {
  error <- observed - predicted
  mse <- mean(error^2)
  c(MSE = mse, RMSE = sqrt(mse), MAE = mean(abs(error)))
}
table5 <- rbind(
  "Final Model" = validation_metrics(validation520$price, validation520$predicted_price),
  "Baseline Model" = validation_metrics(validation520$price, validation520$baseline_prediction),
  "Training Mean" = validation_metrics(validation520$price, validation520$mean_price_prediction)
)
print(table5)

# We also give the percent by which the MSE of the final model is lower than
# the MSE of the baseline model and of the training mean.
print(100 * (1 - table5["Final Model", "MSE"] /
               table5[c("Baseline Model", "Training Mean"), "MSE"]))

# Figure 7: we plot the observed against the predicted sale prices. The dashed
# line marks perfect prediction. The y axis title is drawn with title() so that
# it does not overlap the tick labels.
plot_validation <- function(data = validation520) {
  old <- par(pty = "s", las = 1, mar = c(4.3, 6, 0.8, 2.5))
  on.exit(par(old))
  limits <- c(0, 5000 * ceiling(max(data$price, data$predicted_price) / 5000))
  plot(data$predicted_price, data$price, xlim = limits, ylim = limits, asp = 1,
       xaxs = "i", yaxs = "i",
       pch = 19, col = adjustcolor("#233D54", alpha.f = 0.48),
       xlab = "Predicted sale price", ylab = "", cex.axis = 0.85)
  title(ylab = "Observed sale price", line = 4.6)
  abline(0, 1, col = "#A44430", lty = 2, lwd = 2)
}
plot_validation()
png("figures/observed_vs_predicted.png", width = 5, height = 5, units = "in", res = 300)
plot_validation()
dev.off()

# We check how the validation errors change with the predicted price and for
# petrol cars. These summaries are descriptive and do not change the model.
validation520$error <- validation520$price - validation520$predicted_price
price_third <- cut(validation520$predicted_price,
                   quantile(validation520$predicted_price, c(0, 1/3, 2/3, 1)),
                   include.lowest = TRUE, labels = c("lowest", "middle", "highest"))
print(tapply(abs(validation520$error), price_third, mean))
print(c(training_petrol = sum(train520$fuel_petrol),
        validation_petrol = sum(validation520$fuel_petrol)))
print(c(petrol = mean(abs(validation520$error[validation520$fuel_petrol == 1])),
        other = mean(abs(validation520$error[validation520$fuel_petrol == 0]))))
