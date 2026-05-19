
import pandas as pd
from pathlib import Path

class HourlyAggregator:

    GROUP_COLS = ["site_id", "richting", "transport_type"]
    TIME_COL = "timestamp_start"
    VALUE_COL = "count"
    METADATA_COLS = [
        "description",
        "sensor_id",
        "longitude",
        "latitude",
        "site_name",
        "operator",
        "road_code",
        "district_code",
        "municipality",
        "install_date",
    ]

    def _aggregate_counts(self, df):    
        print("Aggregating to hourly resolution...")
        print(f" input: {len(df)} rows (15-min)")

        hour = df[self.TIME_COL].dt.floor("h")

        grouped = (
            df.groupby(self.GROUP_COLS + [hour], observed=True)[self.VALUE_COL]
            .sum()
            .reset_index()
        )
        grouped = grouped.rename(columns={self.TIME_COL: "timestamp_hour"})
        return grouped
    
    def _build_metadata(self, df):
       return (
           df.groupby(self.GROUP_COLS, observed=True)[self.METADATA_COLS]
              .first()
              .reset_index()
       )
    
    def aggregate(self, df, use_cache=True, cache_dir=None):

        cache_path = None
        if use_cache and cache_dir is not None:
            cache_path = Path(cache_dir) / "hourly.Parquet"
            if cache_path.exists():
                print(f"Loading hourly data from cache: {cache_path}")
                return pd.read_parquet(cache_path)

        print("Aggregating to hourly resolution... ")
        print(f"  Input: {len(df):,} rows (15-min)")

        print("  Step 1/2: summing counts to hourly...")
        hourly = self._aggregate_counts(df)
        print(f"    {len(hourly):,} hourly rows produced.")

        print("  Step 2/2: reattaching station metadata...")
        metadata = self._build_metadata(df)
        hourly = hourly.merge(metadata, on=self.GROUP_COLS, how="left")
        print(f"    Final shape: {hourly.shape}")

        if cache_path is not None:
            print(f"Saving to cache: {cache_path}")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            hourly.to_parquet(cache_path, index=False)

        return hourly


       
   
