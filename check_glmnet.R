# Checks the from-scratch LASSO in analysis.R against glmnet.
# Both minimize RSS/(2n) + lambda * sum(|beta_j|) on standardized predictors,
# so the coefficient paths should agree up to the convergence tolerance.
# Run from the repository root:  Rscript check_glmnet.R

pdf(NULL)                                    # keep analysis.R's plots off screen
invisible(capture.output(source("analysis.R")))
library(glmnet)

x <- as.matrix(train520[candidate_terms])
y <- log(train520$price)
ours <- lasso_path(x, y, lambda)
reference <- glmnet(x, y, lambda = lambda, standardize = TRUE,
                    thresh = 1e-14, maxit = 1e7)

# lasso_path() returns coefficients on the standardized scale; glmnet returns
# them on the original scale, so divide ours by the predictor scales.
difference <- max(abs(ours$coefficients / ours$scale - as.matrix(reference$beta)))
cat(sprintf("Largest coefficient difference over %d lambda values: %.1e\n",
            length(lambda), difference))
stopifnot(difference < 1e-6)
cat("OK: the from-scratch LASSO matches glmnet.\n")
