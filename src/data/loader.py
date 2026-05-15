import pandas as pd
from pathlib import Path


class CyclingDataLoader:
    """
    Loads and merges the three AWV fietstellingen datasets:
    - Monthly counts CSVs  (data202106.csv, data202105.csv, ...)
    - Sites metadata       (sites.csv)
    - Directions metadata  (richtingen.csv)
    """

    COUNTS_COLUMNS = [
        "site_id",
        "richting",
        "transport_type",
        "timestamp_start",
        "timestamp_end",
        "count",
    ]

    SITES_COLUMNS = [
        "site_id",
        "sensor_id",
        "longitude",
        "latitude",
        "site_name",
        "operator",
        "road_code",
        "district_code",
        "municipality",
        "interval_minutes",
        "install_date",
    ]

    RICHTINGEN_COLUMNS = [
        "site_id",
        "richting",
        "description",
    ]

    def __init__(self, data_dir, start=None, end=None):
        """
        Parameters
        ----------
        data_dir : str or Path
            Folder containing all raw CSV files.
        start : str, optional
            Earliest month to load, e.g. "2021-01". Loads all if None.
        end : str, optional
            Latest month to load, e.g. "2021-12". Loads all if None.
        """
        self.data_dir = Path(data_dir)
        self.start = start
        self.end = end

    
    # Private helpers 
    

    def _load_counts(self):
        """
        Discovers all monthly count files, filters by date range if
        requested, reads each one, and concatenates them.
        """
        # 1. Find every file matching the pattern  data*.csv
        count_files = sorted(self.data_dir.glob("data*.csv"))

        if not count_files:
            raise FileNotFoundError(
                f"No count files (data*.csv) found in {self.data_dir}"
            )

        # 2. Optionally filter by date range
        if self.start or self.end:
            start_str = self.start.replace("-", "") if self.start else "000000"
            end_str = self.end.replace("-", "") if self.end else "999999"
            count_files = [
                f for f in count_files
                if start_str <= f.stem[4:] <= end_str
                # f.stem  →  "data202106"
                # f.stem[4:]  →  "202106"   (characters from index 4 onwards)
            ]

        # 3. Read each file and collect into a list of dataframes
        dfs = []
        for filepath in count_files:
            df = pd.read_csv(
                filepath,
                header=None,           
                names=self.COUNTS_COLUMNS,
                dtype={
                    "site_id": int,
                    "count": float,
                    "richting": "category",
                    "transport_type": "category",
                    },
                parse_dates=["timestamp_start", "timestamp_end"],
            )
            dfs.append(df)

        # 4. Stack all months into one dataframe
        counts = pd.concat(dfs, ignore_index=True)
        return counts

    def _load_sites(self):
        """Reads sites.csv"""
        filepath = self.data_dir / "sites.csv"
        sites = pd.read_csv(
            filepath,
            header=None,
            names=self.SITES_COLUMNS,
            dtype={
                "site_id": int,
                "site_name": "category",
                "operator": "category",
                "municipality": "category",
                },
            parse_dates=["install_date"],
        )
        return sites

    def _load_directions(self):
        """
        Reads richtingen.csv.
        Filters out debug entries (IN/OUT) since those are test sensors.
        """
        filepath = self.data_dir / "richtingen.csv"
        richtingen = pd.read_csv(
            filepath,
            header=None,
            names=self.RICHTINGEN_COLUMNS,
            dtype={
                "site_id": int,
                "richting": "category",
                "description": "category",
                },
        )

        # Drop rows where richting is "IN/OUT"
        debug_mask = richtingen["richting"] == "IN/OUT"
        n_debug = debug_mask.sum()
        if n_debug > 0:
            print(f"  Dropping {n_debug} debug (IN/OUT) rows from richtingen.")
        richtingen = richtingen[~debug_mask].copy()

        return richtingen

    def _merge(self, counts, sites, richtingen):
        """
        Joins the three dataframes:
          counts  LEFT JOIN  richtingen  ON (site_id, richting)
          result  LEFT JOIN  sites       ON  site_id
        """
        # Step 1: attach direction labels to counts
        merged = counts.merge(
            richtingen,
            on=["site_id", "richting"],   
            how="left",
        )

        # Step 2: attach station metadata
        merged = merged.merge(
            sites,
            on="site_id",
            how="left",
        )

        return merged

    
    # Public interface

    def load(self, use_cache=True):
        # Defines where the cache file lives
        cache_path = self.data_dir.parent / "processed" / "merged.parquet"

        # If cache exists, load it directly
        if use_cache and cache_path.exists():
            print(" Loading from cache...")
            df = pd.read_parquet(cache_path)
            print(f"  Loaded {len(df):,} rows from cache.")
            return df

        # Otherwise do the full loading pipeline
        print("Loading counts data...")
        counts = self._load_counts()
        print(f"  {len(counts):,} rows loaded from counts files.")

        print("Loading sites metadata...")
        sites = self._load_sites()
        print(f"  {len(sites)} stations found.")

        print("Loading directions metadata...")
        richtingen = self._load_directions()
        print(f"  {len(richtingen)} directions found.")

        print("Merging datasets...")
        df = self._merge(counts, sites, richtingen)
        print(f"  Final dataframe: {len(df):,} rows, {len(df.columns)} columns.")

        # Save to cache for next time
        print("Saving to cache...")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
        print(f"  Saved to {cache_path}")

        return df