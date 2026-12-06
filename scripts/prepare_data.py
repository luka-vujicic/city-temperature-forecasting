"""
Builds data/city_temperatures.csv from Berkeley Earth's 'GlobalLandTemperaturesByMajorCity.csv'
(Kaggle: berkeleyearth/climate-change-earth-surface-temperature-data).

    python scripts/prepare_data.py path/to/GlobalLandTemperaturesByMajorCity.csv
"""

import sys
from pathlib import Path

import pandas as pd

START, END = "1980-01-01", "2012-12-01"


def parse_coord(s):
    value, hemi = float(s[:-1]), s[-1]
    return -value if hemi in "SW" else value


def main(src):
    df = pd.read_csv(src, parse_dates=["dt"])
    df = df[(df.dt >= START) & (df.dt <= END)]
    meta = df.groupby("City").agg(country=("Country", "first"), lat=("Latitude", "first"), lon=("Longitude", "first"))
    meta["lat"], meta["lon"] = meta.lat.map(parse_coord), meta.lon.map(parse_coord)
    wide = df.pivot(index="dt", columns="City", values="AverageTemperature").round(3)
    assert not wide.isna().any().any(), "missing values in the selected window"
    out = Path(__file__).resolve().parents[1] / "data"
    wide.index.name = "month"
    wide.to_csv(out / "city_temperatures.csv")
    meta.round(2).to_csv(out / "cities.csv")
    print(f"{wide.shape[1]} cities x {wide.shape[0]} months -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
