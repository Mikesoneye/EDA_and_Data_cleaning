# EDA_and_Data_cleaning
## Business objective
### Understand the factors associated with insurance premium amounts and prepare reliable data for a regression model. The target is Premium Amount.
## Dataset
### **Dataset file:** [Download Dataset] (Downloads\Insurance Premium Prediction Dataset.csv)
## Tools
+ Python
+ Pandas
+ Numpy
+ Seaborn
+ Matplotlib

``` python
# 1. Import the libraries used in this notebook
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Make tables and plots easier to read
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
sns.set_theme(style="whitegrid", palette="Set2")
```

``` python
# 2. Load the dataset
# Change this path if you move the CSV file.
DATA_PATH = r"C:\Users\paragon\Downloads\Insurance Premium Prediction Dataset.csv"

df = pd.read_csv(DATA_PATH)

# Display the first five records
display(df.head())
```
``` python
# 3. Understand the size and structure of the dataset
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])
print("\nColumn names:")
print(df.columns.tolist())

print("\nData types and non-null counts:")
df.info()

print("\nStatistical summary of numerical columns:")
display(df.describe().T)
```

``` python
# 4. Check duplicate records
duplicate_count = df.duplicated().sum()
print("Number of completely duplicated rows:", duplicate_count)

# Remove exact duplicate rows if any exist.
df = df.drop_duplicates().copy()
print("Shape after duplicate check:", df.shape)
```

``` python
# 5. Inspect missing values
missing_summary = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percent": df.isna().mean() * 100
}).sort_values("missing_percent", ascending=False)

display(missing_summary)

# Visualize missing-value percentages
plt.figure(figsize=(12, 6))
missing_summary["missing_percent"].plot(kind="bar")
plt.title("Percentage of Missing Values by Column")
plt.ylabel("Missing values (%)")
plt.xlabel("Column")
plt.xticks(rotation=75, ha="right")
plt.tight_layout()
plt.show()
```
<img width="1014" height="509" alt="Screenshot 2026-12-20 182128" src="https://github.com/user-attachments/assets/046f86fe-8149-49db-a17f-651c136c3ab7" />


``` python
# 6. Inspect categorical values
categorical_columns = df.select_dtypes(include=["object"]).columns.tolist()

for column in categorical_columns:
    print(f"\\n{column}:")
    print(df[column].value_counts(dropna=False).head(20))
```

``` python
# 7. Convert Policy Start Date to datetime
# errors='coerce' converts malformed date strings to NaT instead of stopping execution.
df["Policy Start Date"] = pd.to_datetime(
    df["Policy Start Date"], errors="coerce"
)

print("Unparseable policy dates:", df["Policy Start Date"].isna().sum())
print("Earliest policy date:", df["Policy Start Date"].min())
print("Latest policy date:", df["Policy Start Date"].max())
```


``` python
# 8. Check numeric ranges and possible unusual values
numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

for column in numeric_columns:
    print(f"\\n{column}")
    print(df[column].describe(percentiles=[0.01, 0.05, 0.50, 0.95, 0.99]))
```


``` python
# 9. Univariate analysis: numerical distributions
numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

for column in numeric_columns:
    plt.figure(figsize=(8, 4))
    sns.histplot(data=df, x=column, bins=40, kde=True)
    plt.title(f"Distribution of {column}")
    plt.tight_layout()
    plt.show()
```
<img width="857" height="302" alt="w1" src="https://github.com/user-attachments/assets/1a1ec54f-bb7b-4e6c-b6b7-a46f0b85ec35" />


``` python
# 10. Univariate analysis: categorical distributions
categorical_columns = df.select_dtypes(include=["object"]).columns.tolist()

for column in categorical_columns:
    plt.figure(figsize=(8, 4))
    order = df[column].value_counts().index
    sns.countplot(data=df, y=column, order=order)
    plt.title(f"Count of categories in {column}")
    plt.tight_layout()
    plt.show()
```
<img width="837" height="310" alt="w2" src="https://github.com/user-attachments/assets/b40f2b17-2420-4372-a8f5-75c6c5f714ec" />


``` python
# 11. Examine the target variable
target = "Premium Amount"

print("Target missing values:", df[target].isna().sum())
print(df[target].describe())
print("Target skewness:", df[target].skew())

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(df[target].dropna(), bins=50, kde=True, ax=axes[0])
axes[0].set_title("Premium Amount distribution")
sns.boxplot(x=df[target], ax=axes[1])
axes[1].set_title("Premium Amount boxplot")
plt.tight_layout()
plt.show()
```
<img width="1038" height="319" alt="w3" src="https://github.com/user-attachments/assets/6afb60b2-907f-42ad-ad9c-f3198daa1e1d" />


``` python
# 12. Bivariate analysis: numerical variables against Premium Amount
# Scatter plots use a sample so that 278k points do not overwhelm the chart.
plot_df = df.dropna(subset=[target]).sample(
    n=min(12000, df[target].notna().sum()), random_state=42
)

numeric_predictors = [
    "Age", "Annual Income", "Number of Dependents", "Health Score",
    "Previous Claims", "Vehicle Age", "Credit Score", "Insurance Duration"
]

for column in numeric_predictors:
    plt.figure(figsize=(7, 4))
    sns.regplot(
        data=plot_df, x=column, y=target,
        scatter_kws={"alpha": 0.2, "s": 12},
        line_kws={"color": "red"}, lowess=False
    )
    plt.title(f"{column} vs Premium Amount (sample)")
    plt.tight_layout()
    plt.show()
```
<img width="1015" height="297" alt="w4" src="https://github.com/user-attachments/assets/c8f5c6b6-ad48-435e-82ba-7b1ef06b3472" />


``` python
# 13. Bivariate analysis: categorical variables against Premium Amount
categorical_predictors = [
    "Gender", "Marital Status", "Education Level", "Occupation",
    "Location", "Policy Type", "Customer Feedback", "Smoking Status",
    "Exercise Frequency", "Property Type"
]

for column in categorical_predictors:
    plt.figure(figsize=(9, 4))
    sns.boxplot(data=df, x=column, y=target)
    plt.title(f"Premium Amount by {column}")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.show()
```


``` python
# 14. Correlation analysis
# Pearson correlation measures linear relationships among numerical columns.
correlation = df.select_dtypes(include=np.number).corr()

plt.figure(figsize=(12, 9))
sns.heatmap(correlation, cmap="coolwarm", center=0, annot=True, fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# Correlations with the target, ordered from strongest positive/negative
display(correlation[target].sort_values(ascending=False).to_frame("correlation_with_premium"))
```


``` python
# 15. Multivariate analysis: premium by policy type and location
plt.figure(figsize=(10, 5))
sns.barplot(
    data=df, x="Policy Type", y=target, hue="Location",
    errorbar=("ci", 95)
)
plt.title("Average Premium by Policy Type and Location")
plt.ylabel("Average Premium Amount")
plt.tight_layout()
plt.show()
```
<img width="986" height="483" alt="w5" src="https://github.com/user-attachments/assets/f50fe06a-107c-46c4-a014-9f98fe7dbc08" />


``` python
# 16. Date-based exploratory analysis
date_df = df.dropna(subset=["Policy Start Date", target]).copy()
date_df["Policy Start Year"] = date_df["Policy Start Date"].dt.year
date_df["Policy Start Month"] = date_df["Policy Start Date"].dt.month

yearly_premium = date_df.groupby("Policy Start Year")[target].agg(["mean", "median", "count"])
display(yearly_premium)

plt.figure(figsize=(9, 4))
yearly_premium["mean"].plot(marker="o")
plt.title("Average Premium by Policy Start Year")
plt.ylabel("Average Premium Amount")
plt.tight_layout()
plt.show()
```
<img width="1070" height="384" alt="w6" src="https://github.com/user-attachments/assets/1ed75f10-fbf2-4c9c-8562-72dffaf68806" />


``` python
# 17. Prepare a cleaned analysis copy
# Rows without a target cannot contribute to supervised model training.
eda_clean = df.dropna(subset=[target]).copy()

# Standardize whitespace in text categories. Missing values remain missing
# so that the modelling pipeline can impute them consistently.
for column in eda_clean.select_dtypes(include=["object"]).columns:
    eda_clean[column] = eda_clean[column].str.strip()

print("Rows available for supervised learning:", len(eda_clean))
print("Rows excluded because Premium Amount is missing:", df[target].isna().sum())
display(eda_clean.head())
```









    


    
