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



    