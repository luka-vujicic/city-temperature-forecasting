from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"


def load(data_dir=DATA):
    """Returns (wide DataFrame months x cities, city metadata DataFrame indexed by city)."""
    wide = pd.read_csv(Path(data_dir) / "city_temperatures.csv", index_col="month", parse_dates=True)
    meta = pd.read_csv(Path(data_dir) / "cities.csv", index_col="City").loc[wide.columns]
    return wide, meta


def split_at(wide, origin_year):
    """Training data = everything before `origin_year`; target = the 12 months of `origin_year`."""
    train = wide[wide.index.year < origin_year]
    test = wide[wide.index.year == origin_year]
    if len(test) != 12:
        raise ValueError(f"{origin_year} is not a complete year in the data")
    return train, test
