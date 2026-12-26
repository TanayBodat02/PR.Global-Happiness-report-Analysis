
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv("global happiness.csv.csv")

print("Dataset Information:")
df.info()

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())


df = df.dropna()


sns.set_theme(style="whitegrid")


top_10 = df.sort_values(
    by="Happiness Score",
    ascending=False
).head(10)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=top_10,
    x="Happiness Score",
    y="Country",
    hue="Country",
    palette="viridis",
    legend=False
)

plt.title("Top 10 Happiest Countries",
          fontsize=14, fontweight="bold")

plt.xlabel("Happiness Score")
plt.ylabel("Country")

plt.tight_layout()
plt.show()

correlation_columns = [
    "Happiness Score",
    "Economy (GDP per Capita)",
    "Family",
    "Health (Life Expectancy)",
    "Freedom",
    "Trust (Government Corruption)",
    "Generosity",
    "Dystopia Residual"
]

corr_matrix = df[correlation_columns].corr()

plt.figure(figsize=(12, 8))

sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title(
    "Correlation Between Happiness and Its Factors",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

factors = [
    ("Economy (GDP per Capita)", "GDP per Capita", "royalblue"),
    ("Family", "Family Support", "seagreen"),
    ("Health (Life Expectancy)", "Life Expectancy", "darkorange")
]

for ax, (col, label, color) in zip(axes, factors):

    sns.regplot(
        data=df,
        x=col,
        y="Happiness Score",
        ax=ax,
        scatter_kws={"alpha": 0.6, "color": color},
        line_kws={"color": "red"}
    )

    ax.set_title(
        f"Happiness vs. {label}",
        fontweight="bold"
    )

    ax.set_xlabel(label)
    ax.set_ylabel("Happiness Score")

plt.tight_layout()
plt.show()


region_happiness = (
    df.groupby("Region")["Happiness Score"]
    .mean()
    .sort_values(ascending=False)
    .reset_index()
)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=region_happiness,
    x="Happiness Score",
    y="Region",
    hue="Region",
    palette="mako",
    legend=False
)

plt.title(
    "Average Happiness Score by Region",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Average Happiness Score")
plt.ylabel("Region")

plt.tight_layout()
plt.show()


print("\n========== PROJECT SUMMARY ==========")

print("Total Countries:", df["Country"].nunique())

print(
    "Highest Happiness Score:",
    df["Happiness Score"].max()
)

print(
    "Lowest Happiness Score:",
    df["Happiness Score"].min()
)

print(
    "Happiest Country:",
    df.loc[df["Happiness Score"].idxmax(), "Country"]
)

print(
    "Least Happy Country:",
    df.loc[df["Happiness Score"].idxmin(), "Country"]
)

print("\nProject Completed Successfully!")
