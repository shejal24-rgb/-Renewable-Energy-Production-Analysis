
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("renewable_energy.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.drop_duplicates()
df["Month"] = df["Date"].dt.month_name()

df["Production_Level"] = np.where(
    df["Production_MWh"] >= 180, "High", "Normal"
)

print(df.head())
print(df.info())
print(df.describe())

print("\nTotal Energy Production:")
print(df["Production_MWh"].sum())

print("\nAverage Production by Energy Source:")
print(df.groupby("Energy_Source")["Production_MWh"].mean())

print("\nCity Wise Production:")
print(df.groupby("City")["Production_MWh"].sum().sort_values(ascending=False))

print("\nEnergy Source Production:")
print(df.groupby("Energy_Source")["Production_MWh"].sum())

print("\nAverage Production by Temperature:")
print(df.groupby("Energy_Source")["Temperature_C"].mean())

print("\nCorrelation:")
print(df[["Production_MWh", "Temperature_C", "Wind_Speed_kmh", "Sunlight_Hours"]].corr())

plt.figure(figsize=(8, 5))
sns.barplot(data=df, x="Energy_Source", y="Production_MWh", estimator="sum", errorbar=None)
plt.title("Total Energy Production by Source")
plt.xlabel("Energy Source")
plt.ylabel("Production (MWh)")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.barplot(data=df, x="City", y="Production_MWh", estimator="sum", errorbar=None)
plt.title("City Wise Renewable Energy Production")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Energy_Source", y="Production_MWh")
plt.title("Production Distribution by Energy Source")
plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))
sns.scatterplot(data=df, x="Sunlight_Hours", y="Production_MWh", hue="Energy_Source")
plt.title("Sunlight Hours vs Energy Production")
plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))
sns.scatterplot(data=df, x="Wind_Speed_kmh", y="Production_MWh", hue="Energy_Source")
plt.title("Wind Speed vs Energy Production")
plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 5))
sns.heatmap(
    df[["Production_MWh", "Temperature_C", "Wind_Speed_kmh", "Sunlight_Hours"]].corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Renewable Energy Correlation Heatmap")
plt.tight_layout()
plt.show()

daily = df.groupby("Date")["Production_MWh"].sum().reset_index()

plt.figure(figsize=(12, 5))
sns.lineplot(data=daily, x="Date", y="Production_MWh", marker="o")
plt.title("Daily Renewable Energy Production")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("\nHighest Production Record:")
print(df.loc[df["Production_MWh"].idxmax()])

print("\nLowest Production Record:")
print(df.loc[df["Production_MWh"].idxmin()])

print("\nProduction Level Count:")
print(df["Production_Level"].value_counts())
