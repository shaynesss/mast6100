# =====================================================================
# LOADING AND MISSING-DATA HANDLING
# Import and skim through data, dropping columns that are mostly empty (>30% missing).
# Then dropped the rows still missing something.
# =====================================================================

df <- read.csv("train.csv")
raw <- df # untouched copy of the original data
str(df) # (structure) each column's type
summary(df) # per-column min, max, mean, quartiles, and count of NAs
names(df) # list of column names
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
nrow(df) 
sum(is.na(df)) 

# =====================================================================
# TARGET DEFINITION, VARIABLE TYPES AND TRAIN/TEST SPLIT
# Checking which end of the 1-8 Response scale is high risk, since Kaggle never documented it.
# Collapsed Response into a binary underwriting decision.
# Converting categorical variables stored as numbers into factors
# Produced a stratified 80/20 split.
# =====================================================================

library(caret)

# Naturally older, heavier applicants are higher risk, so likely at which
# end of the scale they cluster is the high-risk end. 
aggregate(cbind(BMI, Ins_Age, Wt) ~ Response, data = df, FUN = mean)

# From this we can make the assumption: 8 = lowest risk, 1 = highest risk.
# class 8 is the youngest, lightest, lowest-BMI group

# Classes 1-3 (high-risk end) are referred to a human underwriter and classes 4-8 can be auto-approved
df$decision <- factor(ifelse(df$Response <= 3, "refer", "approve"), levels = c("approve", "refer"))

prop.table(table(df$decision)) * 100

df$Response <- NULL # target is derived from it, so it can't be a predictor
df$Id <- NULL # row label, carries no information about the applicant

# Medical_History_2 is dropped as 579 levels is too sparse to estimate
df$Medical_History_2 <- NULL

# Kaggle's data dictionary lists these as categorical, but they're stored numerically,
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

# Stratified split keeps the refer/approve ratio the same in both sets.
set.seed(42)
train_idx <- createDataPartition(df$decision, p = 0.8, list = FALSE)
train_set <- df[train_idx, ]
test_set  <- df[-train_idx, ]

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
cont_pred <- data.frame(stack(train_set[c("BMI", "Ins_Age", "Wt", "Ht")]),
                        decision = rep(train_set$decision, 4))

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
  refer   = colMeans(train_set[train_set$decision == "refer", key_w]),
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
  normal  <- names(which.max(table(train_set[[col]])))
  flagged <- train_set[[col]] != normal
  data.frame(refer   = mean(flagged[train_set$decision == "refer"]),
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
  normal  <- names(which.max(table(train_set[[col]])))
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



    