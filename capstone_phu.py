import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD

DATA_FILE = "data/capstone_finance.csv"

df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDescriptive statistics:")
print(df.describe())

print("\nColumn names:")
print(df.columns.tolist())

print("\nDuplicate rows:")
print(df.duplicated().sum())
# 2. CLEAN DATA

raw_rows = len(df)

# Standardize column names
df.columns = df.columns.str.strip().str.lower()
df.columns = df.columns.str.replace(" ", "_")

# Remove duplicate rows
df = df.drop_duplicates().copy()

# Convert currency columns to numbers
for col in ["loan_amount", "profit"]:
    df[col] = df[col].str.replace(
        r"[$,]", "", regex=True
    )
    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    )

# Convert application dates
df["application_date"] = pd.to_datetime(
    df["application_date"],
    format="mixed",
    errors="coerce"
)

# Standardize text columns
for col in ["industry", "region", "loan_status"]:
    df[col] = df[col].str.strip().str.title()

# Handle missing regions
df["region"] = df["region"].fillna("Unknown")

# Replace invalid credit scores with missing values
df.loc[
    ~df["credit_score"].between(300, 850),
    "credit_score"
] = float("nan")

# Print cleaning results
print("\n--- CLEANING RESULTS ---")
print("Original rows:", raw_rows)
print("Cleaned rows:", len(df))
print("Rows removed:", raw_rows - len(df))

print("\nRemaining missing values:")
print(df.isnull().sum())
# Inspect categorical values

print("\nIndustry categories:")
print(df["industry"].value_counts())

print("\nRegion categories:")
print(df["region"].value_counts())

print("\nLoan status categories:")
print(df["loan_status"].value_counts())

# Inspect numerical values

print("\nNumerical statistics:")
print(df.describe().to_string())

print("\nInterest rate range:")
print(df["interest_rate"].min())
print(df["interest_rate"].max())

print("\nLoan term counts:")
print(df["term_months"].value_counts())

print("\nUnusually large employee counts:")
print(df[df["employees"] > 500].to_string())

print("\nNonpositive loan amounts:")
print(df[df["loan_amount"] <= 0].to_string())

print("\nDuplicate loan IDs:")
print(df["loan_id"].duplicated().sum())
# Finish cleaning industry names
df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction"
})

# Treat suspicious employee counts as missing
df.loc[df["employees"] == 9999, "employees"] = float("nan")

# Final cleaning verification
print("\n--- FINAL CLEANING RESULTS ---")
print("Final shape:", df.shape)

print("\nCorrected industry categories:")
print(df["industry"].value_counts())

print("\nRemaining missing values:")
print(df.isnull().sum())
# 3. DERIVED COLUMNS

# Identify defaulted loans
df["is_default"] = (df["loan_status"] == "Default").astype(int)

# Calculate profit as a percentage of loan amount
df["profit_margin"] = (
    df["profit"] / df["loan_amount"]
) * 100

# Extract application month
df["application_month"] = (
    df["application_date"].dt.to_period("M")
)

# Convert loan term from months to years
df["term_years"] = df["term_months"] / 12

# Categorize credit scores
df["credit_category"] = pd.cut(
    df["credit_score"],
    bins=[299, 579, 669, 739, 799, 850],
    labels=[
        "Poor",
        "Fair",
        "Good",
        "Very Good",
        "Exceptional"
    ]
)

print("\n--- DERIVED COLUMNS ---")
print(df.head().to_string())
# 4. DESCRIPTIVE SUMMARY

print("\n--- PORTFOLIO SUMMARY ---")

print(f"Total loans: {len(df):,}")

print(f"Total loan amount: ${df['loan_amount'].sum():,.2f}")

print(f"Average loan amount: ${df['loan_amount'].mean():,.2f}")

print(f"Total profit: ${df['profit'].sum():,.2f}")

print(f"Average profit: ${df['profit'].mean():,.2f}")

print(f"Average interest rate: {df['interest_rate'].mean():.2f}%")

print(f"Average credit score: {df['credit_score'].mean():.2f}")

print(f"Default rate: {df['is_default'].mean() * 100:.2f}%")

print("\nLoan status distribution:")
print(df["loan_status"].value_counts())
# Prepare charts folder

import os

os.makedirs("charts", exist_ok=True)

sns.set_theme(style="whitegrid")
# 5. BUSINESS QUESTION 1
# Which industries generate the most profit?

industry_profit = df.groupby("industry").agg(
    total_profit=("profit", "sum"),
    average_profit=("profit", "mean"),
    total_loans=("loan_id", "count")
).sort_values("total_profit", ascending=False)

print("\n--- Q1: PROFIT BY INDUSTRY ---")
print(industry_profit.round(2).to_string())

# Create bar chart
plt.figure(figsize=(10, 6))

colors = [
    "seagreen" if x >= 0 else "indianred"
    for x in industry_profit["total_profit"]
]

plt.barh(
    industry_profit.index,
    industry_profit["total_profit"],
    color=colors
)

plt.gca().invert_yaxis()
plt.axvline(0, color="black", linewidth=1)

plt.title("Total Loan Profit by Industry")
plt.xlabel("Total Profit ($)")
plt.ylabel("Industry")
plt.ticklabel_format(style="plain", axis="x")

plt.tight_layout()
plt.savefig("charts/q1_industry_profit.png", dpi=300)
plt.close()
# 6. BUSINESS QUESTION 2
# How do default rates differ by credit score?

credit_data = df.dropna(subset=["credit_score"])

credit_risk = credit_data.groupby(
    "credit_category", observed=True
).agg(
    total_loans=("loan_id", "count"),
    total_defaults=("is_default", "sum"),
    default_rate=("is_default", "mean")
)

credit_risk["default_rate"] *= 100

print("\n--- Q2: DEFAULT RATE BY CREDIT SCORE ---")
print(credit_risk.round(2).to_string())

# Create bar chart
plt.figure(figsize=(9, 6))

bars = plt.bar(
    credit_risk.index.astype(str),
    credit_risk["default_rate"],
    color="steelblue"
)

plt.bar_label(bars, fmt="%.2f%%", padding=3)

plt.title("Loan Default Rate by Credit Score")
plt.xlabel("Credit Score Category")
plt.ylabel("Default Rate (%)")
plt.ylim(0, credit_risk["default_rate"].max() * 1.2)

plt.tight_layout()
plt.savefig("charts/q2_credit_default.png", dpi=300)
plt.close()
# 7. BUSINESS QUESTION 3
# Which regions have the highest default rates?

region_data = df[df["region"] != "Unknown"]

region_risk = region_data.groupby("region").agg(
    total_loans=("loan_id", "count"),
    total_defaults=("is_default", "sum"),
    default_rate=("is_default", "mean"),
    total_profit=("profit", "sum")
)

region_risk["default_rate"] *= 100

region_risk = region_risk.sort_values(
    "default_rate", ascending=False
)

print("\n--- Q3: DEFAULT RATE BY REGION ---")
print(region_risk.round(2).to_string())

# Create bar chart
plt.figure(figsize=(9, 6))

bars = plt.bar(
    region_risk.index,
    region_risk["default_rate"],
    color="darkorange"
)

plt.bar_label(bars, fmt="%.2f%%", padding=3)

plt.axhline(
    df["is_default"].mean() * 100,
    color="red",
    linestyle="--",
    label="Overall Default Rate"
)

plt.title("Loan Default Rate by Florida Region")
plt.xlabel("Region")
plt.ylabel("Default Rate (%)")
plt.ylim(
    0,
    max(
        region_risk["default_rate"].max(),
        df["is_default"].mean() * 100
    ) * 1.25
)

plt.legend()
plt.tight_layout()
plt.savefig("charts/q3_region_default.png", dpi=300)
plt.close()
# 8. SAVE CLEANED DATA

df.to_csv(
    "data/capstone_finance_clean.csv",
    index=False
)

print("\n--- PROJECT COMPLETE ---")
print("Cleaned dataset saved successfully.")
print("Final rows:", len(df))
print("Final columns:", len(df.columns))
print("All three charts saved in the charts folder.")