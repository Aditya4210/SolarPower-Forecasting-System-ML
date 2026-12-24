"""Compare the three models with a random split and a time-based split.

Run from the project root:  python src/evaluate.py
"""
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

FEATURES = ["hour", "day", "month", "is_day"]
TARGET = "AC_POWER"


def load_data(path="data/solar_data.csv"):
    """Same cleaning steps as the training scripts."""
    df = pd.read_csv(path)
    df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"], dayfirst=True)
    df = df.drop_duplicates().sort_values("DATE_TIME")
    df = df[(df["DC_POWER"] >= 0) & (df["AC_POWER"] > 0)]
    df["hour"] = df["DATE_TIME"].dt.hour
    df["day"] = df["DATE_TIME"].dt.day
    df["month"] = df["DATE_TIME"].dt.month
    df["is_day"] = df["hour"].between(6, 18).astype(int)
    return df


def get_models():
    return {
        "Decision Tree": DecisionTreeRegressor(max_depth=4, random_state=42),
        "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=2)),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42
        ),
    }


def report(title, train, test):
    print(f"\n{title} (train {len(train)} rows, test {len(test)} rows)")
    for name, model in get_models().items():
        model.fit(train[FEATURES], train[TARGET])
        pred = model.predict(test[FEATURES])
        mae = mean_absolute_error(test[TARGET], pred)
        rmse = mean_squared_error(test[TARGET], pred) ** 0.5
        r2 = r2_score(test[TARGET], pred)
        print(f"{name:<15} MAE {mae:7.2f}  RMSE {rmse:7.2f}  R2 {r2:.3f}")

    # Simple baseline: average power for each hour in the training data
    pred = test["hour"].map(train.groupby("hour")[TARGET].mean())
    mae = mean_absolute_error(test[TARGET], pred)
    rmse = mean_squared_error(test[TARGET], pred) ** 0.5
    print(f"{'Hourly average':<15} MAE {mae:7.2f}  RMSE {rmse:7.2f}  "
          f"R2 {r2_score(test[TARGET], pred):.3f}")


if __name__ == "__main__":
    data = load_data()
    train, test = train_test_split(data, test_size=0.2, random_state=42)
    report("Random 80/20 split", train, test)

    # Train on the earlier days, test on the last 7 days
    cutoff = data["DATE_TIME"].dt.normalize().max() - pd.Timedelta(days=6)
    report(
        f"Time-based split, test from {cutoff.date()}",
        data[data["DATE_TIME"] < cutoff],
        data[data["DATE_TIME"] >= cutoff],
    )
