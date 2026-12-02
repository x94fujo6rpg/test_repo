"""Load seaborn's built-in Titanic data, clean it, engineer features, and export CSV."""

from pathlib import Path

import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parent
DATA_HOME = ROOT / ".seaborn_data"
OUTPUT = ROOT / "titanic_cleaned.csv"


def main() -> None:
    df = sns.load_dataset("titanic", data_home=str(DATA_HOME)).copy()

    # Impute age within passenger class and sex; use the overall median as fallback.
    age_group_medians = df.groupby(["pclass", "sex"], observed=True)["age"].transform("median")
    df["age"] = df["age"].fillna(age_group_medians).fillna(df["age"].median())

    # Only two embarkation records are missing, so use the most frequent port.
    for column in ("embarked", "embark_town"):
        df[column] = df[column].fillna(df[column].mode().iloc[0])

    # Drop fields that are redundant or too incomplete for useful imputation.
    df = df.drop(columns=["class", "deck", "embark_town", "alive"])

    # Engineer family and fare features, plus a compact ordinal age band.
    df["family_size"] = df["sibsp"] + df["parch"] + 1
    df["fare_per_person"] = df["fare"] / df["family_size"]
    df["age_band"] = pd.cut(
        df["age"],
        bins=[-float("inf"), 12, 18, 35, 60, float("inf")],
        labels=[0, 1, 2, 3, 4],
    ).astype("int64")

    # Convert categorical and boolean inputs to numeric columns for analysis.
    df["alone"] = df["alone"].astype("int8")
    df["adult_male"] = df["adult_male"].astype("int8")
    df = pd.get_dummies(
        df,
        columns=["sex", "who", "embarked"],
        dtype="int8",
    )

    # Stable column order makes the exported file predictable.
    columns = [
        "survived", "pclass", "age", "age_band", "sibsp", "parch", "family_size",
        "fare", "fare_per_person", "adult_male", "alone",
        "sex_female", "sex_male", "who_child", "who_man", "who_woman",
        "embarked_C", "embarked_Q", "embarked_S",
    ]
    df = df[columns]
    df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

    print(f"Saved {len(df)} rows and {len(df.columns)} columns to {OUTPUT.name}")
    print(f"Remaining missing values: {int(df.isna().sum().sum())}")


if __name__ == "__main__":
    main()
