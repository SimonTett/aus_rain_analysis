"""
Compare anaprop from ERA5 classification and Annabel Bowden's analysis
Site	Code	Year	Month	Day	Hour	Minute

"""

import pathlib
import pandas as pd


import ausLib
import xarray


def read_anaprop_excel(path: str | pathlib.Path, *, time_col: str = "time") -> pd.DataFrame:
    """Read Annabel Bowden's anaprop spreadsheet and add a timestamp column."""
    df = pd.read_excel(
        path,
        parse_dates={time_col: ["Year", "Month", "Day", "Hour", "Minute"]},
        date_format={time_col: "%Y %m %d %H %M"},
    )
    #df[["Site", "Code"]] = df[["Site", "Code"]].apply(lambda col: col.strip())
    return df

# Get in Annabel Bowden's anaprop data. WHich seems to cover 10 years
df = read_anaprop_excel("Anaprop_data/potential_anaprop_clean.xlsx")
melbourne_data = df[df.Site == "Melbourne"]
Wtakone_data = df[df.Site == "West Takone"]
# get the anaprop data from ERA5
era5_melbourne  = xarray.load_dataset(ausLib.data_dir / "era5_anaprop/Melbourne_era5_anaprop_all.nc")
era5_West_Takone  = xarray.load_dataset(ausLib.data_dir / "era5_anaprop/WTakone_era5_anaprop_all.nc")

# now find times that match. Pick the nearest time with a tolerance of 30 mins.
melbourne_anaprop = era5_melbourne.sel(time=melbourne_data.time.dt.strftime("%Y-%m-%d").unique())#, method="nearest", tolerance=pd.Timedelta( "30 min"))
Wtakone_anaprop = era5_West_Takone.sel(time=Wtakone_data.time.values, method="nearest", tolerance=pd.Timedelta( "30 min"))

for era,anaprop_dates in zip([era5_melbourne,era5_West_Takone], [melbourne_anaprop,Wtakone_anaprop]):
    target_dates = pd.to_datetime(anaprop_dates.time).normalize()
    mask =era.time.dt.floor("D").isin(target_dates)
    matched = era.sel(time=era.time[mask])
    expected_fraction = float(era.anaprop.sum()/era.anaprop.count()) # expected fraction of days with anaprop
    expected_count = int(round(float(expected_fraction*matched.anaprop.count()),0))
    print(f"{era.attrs['site']}: {int(matched.anaprop.sum())} matches out of {int(matched.anaprop.count())} and, if random, {expected_count} expected")





