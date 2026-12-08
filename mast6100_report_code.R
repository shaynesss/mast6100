# =====================================================================
# LOADING AND MISSING-DATA HANDLING
# Import and skim through data, dropping columns that are mostly empty (>30% missing)
# Then dropped the rows still missing something
# =====================================================================

df <- read.csv("train.csv")
raw <- df # untouched copy of the original data
str(df) # (structure) each column's type
summary(df) # per-column min, max, mean, quartiles, and count of NAs
table(df$Response) # how many applicants fall into each of the 8 risk classes

# grouping > 30% null variables in their columns
x <- names(colSums(is.na(df))[colSums(is.na(df)) / nrow(df) * 100 > 30])

# drop the grouped column above
df <- df[, !(names(df) %in% x)] 

# verifying count of columns with > 30% nulls
colSums(is.na(df))[colSums(is.na(df)) / nrow(df) * 100 > 30]

mean(rowSums(is.na(df)) > 0) * 100 # checking percentage of nulls: 39.4537
colSums(is.na(df)) # employment_info_6 still contains a significant no of nulls

df <- df[, names(df) != "Employment_Info_6"]
mean(rowSums(is.na(df)) > 0) * 100 # now 24.7453

# dropped columns with missing values > 30%, removes cause of every row looking incomplete
# dropped rows with missing values in the remaining columns
# dropped the columns before the rows as wow-level dropping alone would delete every row, 
# because all 59,381 raw rows have at least one missing value.

df <- df[complete.cases(df), ]

# Compares referral rate, age and BMI of kept vs dropped rows.
kept <- complete.cases(raw[, !(names(raw) %in% c(x, "Employment_Info_6"))])
aggregate(cbind(refer = Response <= 3, Ins_Age, BMI) ~ kept, data = raw, FUN = mean)

# Dropped rows were younger (age 0.35 vs 0.42) and less often referred (20.5% vs 24.1%)
# BMI is similar
# removal was not neutral. The sample is slightly older and higher-risk than the full applicant pool

# =====================================================================
# TARGET DEFINITION, VARIABLE TYPES AND TRAIN/TEST SPLIT
# Checking which end of the 1-8 Response scale is high risk, since Kaggle never documented it
# Collapsed Response into a binary underwriting decision
# Converting categorical variables stored as numbers into factors
# Produced a stratified 80/20 split
# =====================================================================

library(caret)

# Naturally older, heavier applicants are higher risk, so likely at which end of the scale they cluster is the high-risk end 
aggregate(cbind(BMI, Ins_Age, Wt) ~ Response, data = df, FUN = mean)

# From this we can make the assumption: 8 = lowest risk, 1 = highest risk
# class 8 is the youngest, lightest, lowest-BMI group

# Classes 1-3 (high-risk end) are referred to a human underwriter and classes 4-8 can be auto-approved
df$decision <- factor(ifelse(df$Response <= 3, "refer", "approve"), levels = c("approve", "refer"))

prop.table(table(df$decision)) * 100

df$Response <- NULL # target is derived from it, so it can't be a predictor
df$Id <- NULL # row label, carries no information about the applicant

# Medical_History_2 is dropped as 579 levels is too sparse to estimate
df$Medical_History_2 <- NULL

# Kaggle's data dictionary lists these as categorical, but they're stored numerically
cat_cols <- c("Product_Info_1", 
              "Product_Info_2", 
              "Product_Info_3", 
              "Product_Info_5",
              "Product_Info_6", 
              "Product_Info_7", 
              "Employment_Info_2", 
              "Employment_Info_3",
              "Employment_Info_5", 
              "InsuredInfo_1",
              "InsuredInfo_2", 
              "InsuredInfo_3",
              "InsuredInfo_4", 
              "InsuredInfo_5", 
              "InsuredInfo_6", 
              "InsuredInfo_7",
              "Insurance_History_1", 
              "Insurance_History_2", 
              "Insurance_History_3",
              "Insurance_History_4", 
              "Insurance_History_7", 
              "Insurance_History_8",
              "Insurance_History_9", 
              "Family_Hist_1",
              paste0("Medical_History_", c(3:9, 11:14, 16:23, 25:31, 33:41))) 

df[cat_cols] <- lapply(df[cat_cols], factor)

# Categories with fewer than 30 applicants are too sparse to estimate,
# and a group that only appears in the test set crashes prediction
for (col in cat_cols) {
  counts <- table(df[[col]])
  rare <- names(counts)[counts < 30]
  if (length(rare) > 0) {
    df[[col]][df[[col]] %in% rare] <- names(which.max(counts))
    df[[col]] <- droplevels(df[[col]])
  }
}

# Stratified split keeps the refer/approve ratio the same in both sets
set.seed(42)
train_idx <- createDataPartition(df$decision, p = 0.8, list = FALSE)
train_set <- df[train_idx, ]
test_set <- df[-train_idx, ]

# =====================================================================
# BEFORE vs AFTER CLEANING
# Summarises what the preprocessing changed
# =====================================================================

comparison <- data.frame(
 Measure = c("Rows", 
              "Columns", 
              "Rows with any missing value (%)",
              "Missing cells", 
              "Categorical (factor) columns", 
              "Target"),
  Before  = c(nrow(raw), ncol(raw),
              round(mean(rowSums(is.na(raw)) > 0) * 100, 1),
              sum(is.na(raw)),
              sum(sapply(raw, is.factor)),
              "Response: 8 ordered risk classes"),
  After   = c(nrow(df), ncol(df),
              round(mean(rowSums(is.na(df)) > 0) * 100, 1),
              sum(is.na(df)),
              sum(sapply(df, is.factor)),
              "decision: refer / approve")
)
knitr::kable(comparison)

# =====================================================================
# EXPLORATORY DATA ANALYSIS
# Test assumptions for a candidate model
# =====================================================================

library(ggplot2)

# Class balance
ggplot(train_set, aes(x = decision)) +
  geom_bar(fill = "royalblue") +
  labs(title = "Class balance", x = NULL, y = "Applicants")

# =====================================================================
# Identifying if class differs on the main continuous predictors
cont_pred <- data.frame(stack(train_set[c("BMI", "Ins_Age", "Wt", "Ht")]), decision = rep(train_set$decision, 4))

ggplot(cont_pred, aes(x = decision, y = values)) +
  geom_boxplot(fill = "royalblue") +
  facet_wrap(~ ind, scales = "free") +
  labs(title = "Continuous predictors by decision", x = NULL, y = NULL)

# Referred applicants are 
# older (median age 0.51 vs 0.40)
# heavier (Wt 0.32 vs 0.28) 
# higher-BMI (0.50 vs 0.44)
# Height shows no difference (0.71 in both)

# =====================================================================
# Identifying linearity in refer rates across tenths of each variable
refer_rate_decile <- function(var) {
  bins <- cut(train_set[[var]], unique(quantile(train_set[[var]], 0:10 / 10)),
              include.lowest = TRUE, labels = FALSE)
  data.frame(variable = var,
             decile = sort(unique(bins)),
             refer_rate = as.numeric(tapply(train_set$decision == "refer", bins, mean)))
}
rates <- do.call(rbind, lapply(c("BMI", "Ins_Age", "Wt", "Product_Info_4"), refer_rate_decile))

ggplot(rates, aes(x = decile, y = refer_rate)) +
  geom_line() + geom_point() +
  facet_wrap(~ variable) +
  labs(title = "Refer rate across deciles", x = "Decile (low to high)", y = "Share referred")

# Refer rates across deciles
# Age rises roughly linearly (16% -> 43%)
# BMI and weight flat-ish to the 8th decile (~25%) then a jump to ~52%.
# a linear term underestimates risk at the top, motivating a quadratic BMI term in the models
# Product_Info_4 lowers referral (35% -> 15%) and flattens from decile 5

# =====================================================================
# Correlation between continuous predictors 
cont_cols <- c("Product_Info_4", 
               "Ins_Age", 
               "Ht", 
               "Wt", 
               "BMI",
               "Employment_Info_1", 
               "Employment_Info_4")
round(cor(train_set[cont_cols]), 2)

# Wt-BMI 0.85 and Ht-Wt 0.61. BMI is computed from height and weight
# besides these the predictors are mostly independent of each other

# =====================================================================
# Does BMI's effect depend on age? 
bmi_bin <- cut(train_set$BMI, quantile(train_set$BMI, 0:5 / 5), include.lowest = TRUE, labels = FALSE)
age_grp <- ifelse(train_set$Ins_Age > median(train_set$Ins_Age), "older", "younger")

inter <- as.data.frame(as.table(tapply(train_set$decision == "refer", list(bmi_bin, age_grp), mean)))

names(inter) <- c("bmi_quintile", "age_group", "refer_rate")

ggplot(inter, aes(x = bmi_quintile, y = refer_rate, colour = age_group, group = age_group)) +
  geom_line() + geom_point() +
  labs(title = "Refer rate by BMI, split by age", x = "BMI quintile", y = "Share referred")

# Older applicants are referred more at every BMI level (22% vs 11% at the lowest quintile). 
# (45% vs 39%) where at very high BMI, age matters less.

# =====================================================================
# Which medical keywords differ most between refer and approve?
key_w <- grep("^Medical_Keyword", names(train_set), value = TRUE)
key_w_table <- data.frame(
  refer = colMeans(train_set[train_set$decision == "refer", key_w]),
  approve = colMeans(train_set[train_set$decision == "approve", key_w])
)
key_w_table$difference <- key_w_table$refer - key_w_table$approve
key_w_table$times_more_common <- key_w_table$refer / key_w_table$approve

# Top 10 by size of difference
round(head(key_w_table[order(abs(key_w_table$difference), decreasing = TRUE), ], 10), 3)

# Every top-10 keyword is more common among referred applicants
# each acts as a risk warning sign does not point towards lower risk
# keyword 3 is the sharpest signal at 16.5% vs 2.3% (~7x)
# so although rare it strongly suggests referral

# =====================================================================
# Which medical history variables differ most between refer and approve?
med_h_cols <- grep("^Medical_History_", cat_cols, value = TRUE)
med_h_table <- do.call(rbind, lapply(med_h_cols, function(col) {
  normal <- names(which.max(table(train_set[[col]])))
  flagged <- train_set[[col]] != normal
  data.frame(refer = mean(flagged[train_set$decision == "refer"]),
             approve = mean(flagged[train_set$decision == "approve"]),
             row.names = col)
}))
med_h_table$difference <- med_h_table$refer - med_h_table$approve
med_h_table$times_more_common <- med_h_table$refer / med_h_table$approve

# Top 10 by size of difference
round(head(med_h_table[order(abs(med_h_table$difference), decreasing = TRUE), ], 10), 3)

# Every top-10 variable's flagged groups are more common among referred applicants
# each acts as a risk warning sign
# Medical_History_23 has the largest gap 45% of referred vs 21% of approved

# =====================================================================
# Which non-medical categorical variables differ most between refer and approve?
other_cols <- setdiff(cat_cols, med_h_cols)
other_table <- do.call(rbind, lapply(other_cols, function(col) {
  normal <- names(which.max(table(train_set[[col]])))
  flagged <- train_set[[col]] != normal
  data.frame(refer   = mean(flagged[train_set$decision == "refer"]),
             approve = mean(flagged[train_set$decision == "approve"]),
             row.names = col)
}))
other_table$difference <- other_table$refer - other_table$approve
other_table$times_more_common <- other_table$refer / other_table$approve

# Top 10 by size of difference
round(head(other_table[order(abs(other_table$difference), decreasing = TRUE), ], 10), 3)

# Non-medical categoricals carry weaker signal than the medical block


# =====================================================================
# MODELLING SETUP
# Each model is validated using:
# GLM: cv.glm (5-fold CV)
# Tree: cv.tree (CV pruning)
# Forest: out-of-bag error          
# Neural net: 5-fold CV (nfolds)
# Packages needed: ROCR, hnp, tree, randomForest
# =====================================================================

library(boot) # cv.glm() and boot()
library(ROCR) # ROC curves
library(hnp) # half-normal residual plot

# ROC plot + "refer" set as the positive class
rocplot <- function(pred, truth, ...) {
  predob <- prediction(pred, truth, label.ordering = c("approve", "refer"))
  perf <- performance(predob, "tpr", "fpr")
  plot(perf, ...)
}

# AUC: 1 = perfect, 0.5 = chance
auc_value <- function(pred, truth) {
  performance(prediction(pred, truth, label.ordering = c("approve", "refer")),
              "auc")@y.values[[1]]
}

# Confusion table and key rates at a given threshold
evaluate <- function(prob, truth, threshold) {
  pred <- factor(prob >= threshold, levels = c(FALSE, TRUE), labels = c("approve", "refer"))
  cm <- table(pred, truth)
  print(cm)
  round(c(AUC = auc_value(prob, truth),
          sensitivity  = cm["refer", "refer"] / sum(cm[, "refer"]), # high-risk caught
          specificity = cm["approve", "approve"] / sum(cm[, "approve"]), # safe approved
          auto_approved = mean(pred == "approve"), # work automated
          accuracy = mean(pred == truth)), 3)
}

# =====================================================================
# MODEL 1: LOGISTIC REGRESSION (GLM)
# Plain: all predictors
# Adjusted: drops Ht and Wt (overlap with BMI) + quadratic BMI term
# =====================================================================

glm_plain <- glm(decision ~ ., data = train_set, family = binomial)
glm_adj <- glm(decision ~ . - Ht - Wt - BMI + poly(BMI, 2),
                 data = train_set, family = binomial)

AIC(glm_plain, glm_adj) # lower = better

# 5-fold CV error, lower = better
set.seed(42)
cv_plain <- cv.glm(train_set, glm_plain, K = 5)$delta[1]

set.seed(42)
cv_adj <- cv.glm(train_set, glm_adj, K = 5)$delta[1]

c(plain = cv_plain, adjusted = cv_adj)
# Adjusted wins on both (AIC 30,360 vs 30,796, CV 0.1350 vs 0.1374)
# Baseline of 24.1% for everyone scores 0.183, so ~26% less error

# =====================================================================
# GLM DIAGNOSTICS (adjusted model)
# Deviance: does the model beat an intercept-only model?
# Half-normal plot: points inside the band = no evidence of poor fit
# =====================================================================

summary(glm_adj) # null vs residual deviance 
# Deviance 39,460 -> 30,024 (24% reduction) so predictors explain far more than the overall referral rate alone

set.seed(42)
hnp(glm_adj) # long loading time + saved ss in document
# Half-normal plot: residuals stay within the simulated envelope across the range, so no evidence of lack of fit.

# =====================================================================
# GLM EVALUATION
# Threshold set on training data to refer 90% of high-risk applicants
# =====================================================================

# Predicted probability of "refer" for each applicant
glm_p_train <- predict(glm_adj, type = "response") # training data
glm_p_test <- predict(glm_adj, newdata = test_set, type = "response") # unseen test data 

# the probability above which 90% of high-risk training applicants fall
glm_thr <- quantile(glm_p_train[train_set$decision == "refer"], 0.10)

# Confusion table and rates at that threshold
evaluate(glm_p_train, train_set$decision, glm_thr)
evaluate(glm_p_test, test_set$decision,  glm_thr)

# ROC curves for training (black) and test (red)
rocplot(glm_p_train, train_set$decision, main = "Logistic regression ROC")
rocplot(glm_p_test, test_set$decision,  add = TRUE, col = "red")

abline(0, 1, lty = 2)
legend("bottomright", c("Training", "Test", "Chance"),
       col = c("black", "red", "black"), lty = c(1, 1, 2))

# Training vs test: 
# AUC 0.820 vs 0.823
# sensitivity 0.900 vs 0.898
# specificity 0.489 vs 0.483
# auto-approved 39.6% vs 39.1%
# Near-identical results and overlapping ROC curves thus no over fitting

# =====================================================================
# GLM INTERPRETATION
# how the odds of referral change per 0.1 increase 
# above 1 = raises risk, below 1 = lowers
# =====================================================================

coefs <- summary(glm_adj)$coefficients
key <- c("Ins_Age", "Product_Info_4", "Employment_Info_1", "Employment_Info_4")

# Medical_History_1 is a count (0-240), so odds ratio per 10 counts
exp(10 * coefs["Medical_History_1", "Estimate"])

knitr::kable(data.frame(odds_ratio_per_0.1 = exp(0.1 * coefs[key, "Estimate"]),
                        p_value = coefs[key, "Pr(>|z|)"]), digits = 3)

# Curved BMI effect
knitr::kable(coefs[c("poly(BMI, 2)1", "poly(BMI, 2)2"), ], digits = 3)

# Odds ratio per 0.1 step: 
# Product_Info_4 lowers referral odds ~8% (p < 0.001)
# age raises them only 2.6% (p = 0.023)
# Employment_Info_1 and _4 not significant.

# Both BMI curve terms highly significant
# Age's steep EDA gradient shrinks once medical history and BMI are held fixed

# =====================================================================
# MODEL 2: CLASSIFICATION TREE
# Pruned by 5-fold CV
# =====================================================================

library(tree)

# Grow a large tree on all predictors (mindev allows larger tree)
tree_fit <- tree(decision ~ ., data = train_set,
                 control = tree.control(nobs = nrow(train_set), mindev = 0.001))
summary(tree_fit)
# 34 leaves, 16 variables, deviance 32,270 (18% below the null 39,460)

# CV deviance for every tree size; lowest = best size
set.seed(42)
tree_cv <- cv.tree(tree_fit, K = 5)
plot(tree_cv$size, tree_cv$dev, type = "b",
     xlab = "Number of leaves", ylab = "CV deviance", main = "Tree size by 5-fold CV")
# CV deviance falls steeply up to 5 leaves (39,460 -> ~34,750) then flat to 34 leaves, so the simplest at 5 is kept

# Simplest tree with the lowest CV deviance
tree_pruned <- prune.tree(tree_fit, best = 5)
summary(tree_pruned)
plot(tree_pruned)
text(tree_pruned, pretty = 0)

# =====================================================================
# TREE EVALUATION
# threshold set on training data to refer 90% of high-risk applicants
# =====================================================================

tree_pruned # each leaf: applicants, prediction, (approve, refer) proportions

tree_p_train <- predict(tree_pruned, train_set)[, "refer"]
tree_p_test <- predict(tree_pruned, test_set)[, "refer"]
tree_thr <- quantile(tree_p_train[train_set$decision == "refer"], 0.10)

evaluate(tree_p_train, train_set$decision, tree_thr)
evaluate(tree_p_test, test_set$decision, tree_thr)

rocplot(tree_p_train, train_set$decision, main = "Classification tree ROC")
rocplot(tree_p_test, test_set$decision, add = TRUE, col = "red")
abline(0, 1, lty = 2)
legend("bottomright", c("Training", "Test", "Chance"),
       col = c("black", "red", "black"), lty = c(1, 1, 2))

# Training vs test:
# AUC 0.715 vs 0.724
# sensitivity 1.000 vs 1.000
# specificity 0 vs 0
# auto-approved 0% vs 0
# Near-identical results and overlapping ROC curves thus no over fitting

# =====================================================================
# MODEL 3: RANDOM FOREST
# Tune mtry (predictors tried per split) by out-of-bag (OOB) AUC
# =====================================================================

library(randomForest)

# Try mtry = 5, 10 (default: sqrt of 115), 20
mtry_grid <- c(5, 10, 20)
oob_auc <- rep(0, 3)
for (i in 1:3) {
  set.seed(42)
  rf <- randomForest(decision ~ ., data = train_set, mtry = mtry_grid[i], ntree = 300)
  oob_auc[i] <- auc_value(predict(rf, type = "prob")[, "refer"], train_set$decision)
}
data.frame(mtry = mtry_grid, OOB_AUC = round(oob_auc, 4)) # higher = better

# set mtry to the best value from the table above
set.seed(42)
rf_fit <- randomForest(decision ~ ., data = train_set, mtry = 10, ntree = 300, importance = TRUE)
# Default majority vote: 81% accuracy but catches only 36% of high-risk applicants, so the 90% threshold is used instead

rf_fit # OOB error rate
varImpPlot(rf_fit, n.var = 15, main = "Random forest: top 15 variables")
# BMI most important, then weight
# Accuracy measure ranks medical flags higher, Gini favours continuous variables 
# BMI, Medical_Keyword_3 and Medical_History_23 also lead in the EDA and the tree

# =====================================================================
# RANDOM FOREST EVALUATION
# Training uses OOB predictions
# =====================================================================

rf_p_oob <- predict(rf_fit, type = "prob")[, "refer"]
rf_p_test <- predict(rf_fit, test_set, type = "prob")[, "refer"]
rf_thr <- quantile(rf_p_oob[train_set$decision == "refer"], 0.10)

evaluate(rf_p_oob, train_set$decision, rf_thr)
evaluate(rf_p_test, test_set$decision, rf_thr)

rocplot(rf_p_oob, train_set$decision, main = "Random forest ROC")
rocplot(rf_p_test, test_set$decision, add = TRUE, col = "red")
abline(0, 1, lty = 2)
legend("bottomright", c("Training (OOB)", "Test", "Chance"),
       col = c("black", "red", "black"), lty = c(1, 1, 2))

# Training (OOB) vs test: 
# AUC 0.818 vs 0.821
# sensitivity 0.900 vs 0.896
# specificity 0.493 vs 0.498
# auto-approved 39.9% vs 40.3%.
# Near-identical results and overlapping ROC curves thus no over fitting

# =====================================================================
# MODEL 4: NEURAL NETWORK 
# h2o standardises numeric inputs and one-hot encodes factors itself
# install.packages("h2o")
# =====================================================================

library(h2o)

h2o.init()

train_h2o <- as.h2o(train_set)
test_h2o <- as.h2o(test_set)
predictors <- setdiff(names(train_set), "decision")

# 1 hidden layer (32 neurons)
nn_1 <- h2o.deeplearning(x = predictors, y = "decision", training_frame = train_h2o,
                         hidden = c(32), epochs = 20,
                         nfolds = 5, fold_assignment = "Stratified",
                         keep_cross_validation_predictions = TRUE,
                         seed = 42, reproducible = TRUE)

# 2 hidden layers (64 then 32 neurons)
nn_2 <- h2o.deeplearning(x = predictors, y = "decision", training_frame = train_h2o,
                         hidden = c(64, 32), epochs = 20,
                         nfolds = 5, fold_assignment = "Stratified",
                         keep_cross_validation_predictions = TRUE,
                         seed = 42, reproducible = TRUE)

data.frame(network = c("1 layer (32)", "2 layers (64, 32)"),
           CV_AUC = round(c(h2o.auc(nn_1, xval = TRUE), h2o.auc(nn_2, xval = TRUE)), 4)) # higher = better

nn_fit <- nn_1 # Setting to the better network from the table above
plot(nn_fit, metric = "logloss") # training loss by epoch where flattening = converged

# =====================================================================
# NEURAL NETWORK EVALUATION
# Training uses cross-validated predictions 
# =====================================================================

nn_p_cv <- as.vector(h2o.cross_validation_holdout_predictions(nn_fit)$refer)
nn_p_test <- as.vector(h2o.predict(nn_fit, test_h2o)$refer)
nn_thr <- quantile(nn_p_cv[train_set$decision == "refer"], 0.10)

evaluate(nn_p_cv, train_set$decision, nn_thr)
evaluate(nn_p_test, test_set$decision, nn_thr)

rocplot(nn_p_cv, train_set$decision, main = "Neural network ROC")
rocplot(nn_p_test, test_set$decision, add = TRUE, col = "red")
abline(0, 1, lty = 2)
legend("bottomright", c("Training (CV)", "Test", "Chance"),
       col = c("black", "red", "black"), lty = c(1, 1, 2))

# CV vs test: 
# AUC 0.799 vs 0.814
# sensitivity 0.900 vs 0.937
# specificity 0.430 vs 0.369
# auto-approved 35.1% vs 29.5%
# Test curve above CV curve so no overfitting.

# =====================================================================
# MODEL COMPARISON (test set)
# ROC curves of all four models
# Bootstrap 95% intervals for AUC and for each model's gap to the GLM
# Operating points at 80/85/90/95% sensitivity
# =====================================================================

# All four test ROC curves
rocplot(glm_p_test, test_set$decision, main = "Test ROC: all models")
rocplot(tree_p_test, test_set$decision, add = TRUE, col = "orange")
rocplot(rf_p_test, test_set$decision, add = TRUE, col = "darkgreen")
rocplot(nn_p_test, test_set$decision, add = TRUE, col = "red")
abline(0, 1, lty = 2)
legend("bottomright",
       c("Logistic regression", "Classification tree", "Random forest", "Neural network", "Chance"),
       col = c("black", "orange", "darkgreen", "red", "black"), lty = c(1, 1, 1, 1, 2))

# Bootstrap
test_probs <- data.frame(truth = test_set$decision, glm = glm_p_test,
                         tree = tree_p_test, rf = rf_p_test, nn = nn_p_test)
auc_stat <- function(data, index) {
  d <- data[index, ]
  c(auc_value(d$glm, d$truth), auc_value(d$tree, d$truth),
    auc_value(d$rf, d$truth), auc_value(d$nn, d$truth))
}
set.seed(42)
auc_boot <- boot(test_probs, auc_stat, R = 1000)

# 95% interval for each model's AUC
auc_ci <- apply(auc_boot$t, 2, quantile, c(0.025, 0.975))
data.frame(model = c("GLM", "Tree", "Forest", "Network"),
           AUC = round(auc_boot$t0, 3),
           lower = round(auc_ci[1, ], 3), upper = round(auc_ci[2, ], 3))

# 95% interval for GLM minus each model
gap <- auc_boot$t[, 1] - auc_boot$t[, 2:4]
data.frame(comparison = c("GLM - Tree", "GLM - Forest", "GLM - Network"),
           gap = round(auc_boot$t0[1] - auc_boot$t0[2:4], 3),
           lower = round(apply(gap, 2, quantile, 0.025), 3),
           upper = round(apply(gap, 2, quantile, 0.975), 3))

# each sensitivity target, the share auto-approved and how many high-risk applicants slip through per 1,000
tradeoff <- function(p, truth, targets = c(0.80, 0.85, 0.90, 0.95)) {
  out <- data.frame(target = targets, sensitivity = 0, auto_approved = 0, missed_per_1000 = 0)
  for (i in 1:4) {
    refer <- p >= quantile(p[truth == "refer"], 1 - targets[i])
    out$sensitivity[i] <- mean(refer[truth == "refer"])
    out$auto_approved[i] <- mean(!refer)
    out$missed_per_1000[i] <- 1000 * mean(!refer & truth == "refer")
  }
  round(out, 3)
}
tradeoff(glm_p_test, test_set$decision)
tradeoff(tree_p_test, test_set$decision)
tradeoff(rf_p_test, test_set$decision)
tradeoff(nn_p_test, test_set$decision)

h2o.shutdown(prompt = FALSE)

# AUC (95% bootstrap interval): 
# GLM 0.823 (0.812-0.832)
# forest 0.821 (0.812-0.831)  
# network 0.814 (0.803-0.825) 
# tree 0.724 (0.711-0.736)

# Gaps to GLM: 
# tree 0.099 (0.087-0.110)
# forest 0.001 (-0.005-0.007)
# network 0.009 (0.002-0.015)
# 80% -> 95% sensitivity halves high-risk slipping through twice (48 -> 24 -> 12 per 1,000) 
# but cuts automation from ~56% to ~26%

