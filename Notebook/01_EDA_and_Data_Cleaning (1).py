#!/usr/bin/env python
# coding: utf-8

# # SecureLife Insurance Premium Prediction — Exploratory Data Analysis
# 
# **Project phase:** Data understanding, cleaning and exploratory analysis  
# **Dataset:** `Insurance Premium Prediction Dataset.csv`
# 
# ## Business objective
# Understand the factors associated with insurance premium amounts and prepare reliable data for a regression model. The target is `Premium Amount`.
# 
# > Run the notebook from top to bottom. Update `DATA_PATH` if the CSV is stored in another folder.
# 

# In[1]:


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


# In[2]:


# 2. Load the dataset
# Change this path if you move the CSV file.
DATA_PATH = r"C:\Users\paragon\Downloads\Insurance Premium Prediction Dataset.csv"

df = pd.read_csv(DATA_PATH)

# Display the first five records
display(df.head())


# In[3]:


# 3. Understand the size and structure of the dataset
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])
print("\nColumn names:")
print(df.columns.tolist())

print("\nData types and non-null counts:")
df.info()

print("\nStatistical summary of numerical columns:")
display(df.describe().T)


# In[4]:


# 4. Check duplicate records
duplicate_count = df.duplicated().sum()
print("Number of completely duplicated rows:", duplicate_count)

# Remove exact duplicate rows if any exist.
df = df.drop_duplicates().copy()
print("Shape after duplicate check:", df.shape)


# In[22]:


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


# In[6]:


# 6. Inspect categorical values
categorical_columns = df.select_dtypes(include=["object"]).columns.tolist()

for column in categorical_columns:
    print(f"\\n{column}:")
    print(df[column].value_counts(dropna=False).head(20))


# In[7]:


# 7. Convert Policy Start Date to datetime
# errors='coerce' converts malformed date strings to NaT instead of stopping execution.
df["Policy Start Date"] = pd.to_datetime(
    df["Policy Start Date"], errors="coerce"
)

print("Unparseable policy dates:", df["Policy Start Date"].isna().sum())
print("Earliest policy date:", df["Policy Start Date"].min())
print("Latest policy date:", df["Policy Start Date"].max())


# In[8]:


# 8. Check numeric ranges and possible unusual values
numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

for column in numeric_columns:
    print(f"\\n{column}")
    print(df[column].describe(percentiles=[0.01, 0.05, 0.50, 0.95, 0.99]))

# These summaries identify values worth investigating.
# Do not delete observations just because they are extreme.


# In[9]:


# 9. Univariate analysis: numerical distributions
numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

for column in numeric_columns:
    plt.figure(figsize=(8, 4))
    sns.histplot(data=df, x=column, bins=40, kde=True)
    plt.title(f"Distribution of {column}")
    plt.tight_layout()
    plt.show()


# In[10]:


# 10. Univariate analysis: categorical distributions
categorical_columns = df.select_dtypes(include=["object"]).columns.tolist()

for column in categorical_columns:
    plt.figure(figsize=(8, 4))
    order = df[column].value_counts().index
    sns.countplot(data=df, y=column, order=order)
    plt.title(f"Count of categories in {column}")
    plt.tight_layout()
    plt.show()


# In[11]:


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


# In[12]:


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


# In[13]:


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


# In[14]:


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


# In[15]:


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


# In[16]:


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


# In[17]:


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


# ## 18. EDA findings — complete after running the notebook
# 
# Use the actual charts and tables generated above to write concise findings. Do not claim that a feature increases premiums unless the analysis supports it.
# 
# Record:
# - Which numerical variables have the strongest observed association with Premium Amount?
# - Which categories show visibly different premium distributions?
# - Is the target skewed? What does that mean for evaluation?
# - Are there missingness patterns that could affect model reliability?
# - Does the policy start date show a time trend?
# - Which patterns may be correlations rather than causal relationships?
# 
# **Data-quality decisions:** Exact duplicates are removed if present; invalid dates become missing; missing target rows are excluded from supervised learning; remaining feature missingness is handled inside the modelling pipeline.
# 
