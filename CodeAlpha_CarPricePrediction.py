import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ------------------------------------
# Create Images Folder
# ------------------------------------
os.makedirs("images", exist_ok=True)

plt.style.use("ggplot")

# ------------------------------------
# Load Dataset
# ------------------------------------
# Expected columns (the standard "car data.csv" / CarDekho used-car dataset):
# Car_Name, Year, Selling_Price, Present_Price, Kms_Driven, Fuel_Type,
# Seller_Type, Transmission, Owner
# Selling_Price / Present_Price are in Lakhs (INR).
# If your downloaded file uses different column names, rename them to
# match the above before running this script.
# Load Dataset
df = pd.read_csv("car data.csv")

# Rename columns to match the code
df = df.rename(columns={
    "Driven_kms": "Kms_Driven",
    "Selling_type": "Seller_Type"
})

print(df.columns)


# ------------------------------------
# Data Cleaning
# ------------------------------------
df = df.dropna()
df = df.drop_duplicates()

print("\nDataset Shape:", df.shape)

# ------------------------------------
# Exploratory Data Analysis
# ------------------------------------
print("\nStatistical Summary:")
print(df.describe())

print("\nFuel Types:", df["Fuel_Type"].unique())
print("Seller Types:", df["Seller_Type"].unique())
print("Transmission Types:", df["Transmission"].unique())

# ------------------------------------
# Feature Engineering
# ------------------------------------
# Brand goodwill: a car's brand (Maruti, Honda, Toyota, ...) carries
# reputation/resale value that the raw model name is too granular to
# capture, so it is pulled out as its own feature.
df["Brand"] = df["Car_Name"].str.split().str[0].str.title()

# Buyers price a car by its age, not the calendar year it was bought,
# so Year is converted into Car_Age relative to the newest listing.
current_year = df["Year"].max() + 1
df["Car_Age"] = current_year - df["Year"]

df = df.drop(columns=["Car_Name", "Year"])

print("\nAverage Selling Price by Brand (Top 10):")
print(
    df.groupby("Brand")["Selling_Price"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

# ------------------------------------
# Graph 1
# Present Price vs Selling Price
# ------------------------------------
plt.figure(figsize=(8, 6))

plt.scatter(df["Present_Price"], df["Selling_Price"])

plt.title("Present (Ex-Showroom) Price vs Selling Price")
plt.xlabel("Present Price (Lakhs)")
plt.ylabel("Selling Price (Lakhs)")

plt.tight_layout()
plt.savefig("images/present_vs_selling_price.png")
plt.show()
plt.close()

# ------------------------------------
# Graph 2
# Car Age vs Selling Price
# ------------------------------------
plt.figure(figsize=(8, 6))

plt.scatter(df["Car_Age"], df["Selling_Price"], color="darkorange")

plt.title("Car Age vs Selling Price")
plt.xlabel("Car Age (Years)")
plt.ylabel("Selling Price (Lakhs)")

plt.tight_layout()
plt.savefig("images/age_vs_selling_price.png")
plt.show()
plt.close()

# ------------------------------------
# Graph 3
# Correlation Heatmap
# ------------------------------------
plt.figure(figsize=(8, 6))

sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.savefig("images/correlation_heatmap.png")
plt.show()
plt.close()

# ------------------------------------
# Graph 4
# Average Selling Price by Fuel Type
# ------------------------------------
plt.figure(figsize=(8, 6))

df.groupby("Fuel_Type")["Selling_Price"].mean().plot(kind="bar", color="steelblue")

plt.title("Average Selling Price by Fuel Type")
plt.xlabel("Fuel Type")
plt.ylabel("Average Selling Price (Lakhs)")
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig("images/fuel_type_vs_price.png")
plt.show()
plt.close()

# ------------------------------------
# Encode Categorical Variables
# ------------------------------------
df_encoded = pd.get_dummies(
    df,
    columns=["Brand", "Fuel_Type", "Seller_Type", "Transmission"],
    drop_first=True
)

# ------------------------------------
# Prepare Data
# ------------------------------------
X = df_encoded.drop(columns=["Selling_Price"])
y = df_encoded["Selling_Price"]

# ------------------------------------
# Train Test Split
# ------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ------------------------------------
# Train Model — Linear Regression
# ------------------------------------
model = LinearRegression()

model.fit(X_train, y_train)

prediction = model.predict(X_test)

print("\nLinear Regression — Model Evaluation")
print("MAE :", mean_absolute_error(y_test, prediction))
print("MSE :", mean_squared_error(y_test, prediction))
print("RMSE :", np.sqrt(mean_squared_error(y_test, prediction)))
print("R2 Score :", r2_score(y_test, prediction))

# ------------------------------------
# Bonus Model — Random Forest Regressor
# Car prices depreciate non-linearly with age and depend on brand in a
# way plain Linear Regression struggles with, so a tree-based model is
# trained for comparison.
# ------------------------------------
rf_model = RandomForestRegressor(n_estimators=200, random_state=42)

rf_model.fit(X_train, y_train)

rf_prediction = rf_model.predict(X_test)

print("\nRandom Forest Regressor — Model Evaluation")
print("MAE :", mean_absolute_error(y_test, rf_prediction))
print("MSE :", mean_squared_error(y_test, rf_prediction))
print("RMSE :", np.sqrt(mean_squared_error(y_test, rf_prediction)))
print("R2 Score :", r2_score(y_test, rf_prediction))

# ------------------------------------
# Actual vs Predicted Graph
# ------------------------------------
plt.figure(figsize=(8, 6))

plt.scatter(y_test, prediction, alpha=0.7, label="Linear Regression")
plt.scatter(y_test, rf_prediction, alpha=0.7, label="Random Forest")
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "k--",
    linewidth=1
)

plt.xlabel("Actual Selling Price (Lakhs)")
plt.ylabel("Predicted Selling Price (Lakhs)")
plt.title("Actual vs Predicted Car Selling Price")
plt.legend()

plt.tight_layout()
plt.savefig("images/actual_vs_predicted.png")
plt.show()
plt.close()

# ------------------------------------
# Feature Impact
# (which factors push price up or down, per Linear Regression)
# ------------------------------------
coefficients = pd.Series(model.coef_, index=X.columns).sort_values(ascending=False)

print("\nTop Features Increasing Selling Price:")
print(coefficients.head(5))

print("\nTop Features Decreasing Selling Price:")
print(coefficients.tail(5))

# ------------------------------------
# Final Insights
# ------------------------------------
best_model_name = "Random Forest" if r2_score(y_test, rf_prediction) > r2_score(y_test, prediction) else "Linear Regression"

print("\n========== PROJECT INSIGHTS ==========")
print(f"Total Records : {len(df)}")
print(f"Average Selling Price : {df['Selling_Price'].mean():.2f} Lakhs")
print(f"Highest Selling Price : {df['Selling_Price'].max()} Lakhs")
print(f"Lowest Selling Price : {df['Selling_Price'].min()} Lakhs")
print(f"Linear Regression R² Score : {r2_score(y_test, prediction):.2f}")
print(f"Random Forest R² Score : {r2_score(y_test, rf_prediction):.2f}")
print(f"Best Performing Model : {best_model_name}")

print("\nKey Takeaways:")
print(
    "- Present (ex-showroom) price and car age are the strongest, most "
    "intuitive drivers of resale value: newer cars with a higher original "
    "price resell for more."
)
print(
    "- Brand carries real 'goodwill' value: some brands hold their resale "
    "price noticeably better than others even at a similar age and price point."
)
print(
    f"- {best_model_name} generalised better on unseen cars here, which fits "
    "the fact that depreciation and brand effects are not purely linear."
)
