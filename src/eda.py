"""Exploratory plots. Run: python -m src.eda"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from . import config
from .preprocess import load_data


def main():
    df = load_data()
    print(df.shape, "| missing:", int(df.isna().sum().sum()), "| duplicates:", int(df.duplicated().sum()))
    print("Attrition rate:", round(df.Attrition.mean() * 100, 1), "%")

    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    sns.countplot(x="Attrition", data=df, ax=ax[0, 0]); ax[0, 0].set_title("Target balance")
    df.groupby("Department").Attrition.mean().mul(100).plot.bar(ax=ax[0, 1], title="Attrition % by department")
    df.groupby("OverTime").Attrition.mean().mul(100).plot.bar(ax=ax[0, 2], title="Attrition % by overtime")
    df.assign(AgeBand=lambda d: __import__("pandas").cut(d.Age, [17, 25, 35, 45, 55, 70])) \
      .groupby("AgeBand", observed=True).Attrition.mean().mul(100).plot.bar(ax=ax[1, 0], title="Attrition % by age band")
    sns.boxplot(x="Attrition", y="MonthlyIncome", data=df, ax=ax[1, 1]); ax[1, 1].set_title("Income vs attrition")
    df.groupby("JobSatisfaction").Attrition.mean().mul(100).plot.bar(ax=ax[1, 2], title="Attrition % by job satisfaction")
    plt.tight_layout(); plt.savefig(config.FIGS / "eda_overview.png", dpi=130); plt.close()

    plt.figure(figsize=(12, 9))
    sns.heatmap(df.select_dtypes("number").corr(), cmap="coolwarm", center=0)
    plt.tight_layout(); plt.savefig(config.FIGS / "eda_correlation.png", dpi=130)


if __name__ == "__main__":
    main()
