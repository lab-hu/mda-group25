from duckdb import df
import pandas as pd
import numpy as np

class TimeFeatureEngineer:
    #First step is to clean the data
    #Second step to build new features 

    

    #By specifying these 3 columns we define a unique stream of traffic data
    def __init__(self, group_cols=["site_id", "richting", "transport_type"]):  
        self.group_cols = group_cols
        self.time_col = "timestamp_hour"                                      #After Anna's aggregation the timestamp is hourly
        self.target_col = "count"                                             #Our goal is to predict the count of cyclists
        
    


    #Preprocessing
    def _clean_sort(self, df):

        #Ensuring that the timestamp is in datetime format
        df[self.time_col] = pd.to_datetime(df[self.time_col])

        #Remove duplicates
        df = df.drop_duplicates()

        #Remove TEST Validatie BRUGGE test leuven site_name as the are not real data 
        df= df[~df["site_name"].isin(["TEST Validatie BRUGGE", "test leuven"])]
        # --- THE FIX: Handle categorical columns safely ---
        cols_to_fill = ["road_code", "district_code", "municipality"]
        
        for col in cols_to_fill:
            # Check if the column exists and is a categorical type
            if col in df.columns and df[col].dtype.name == 'category':
                # Add "Unknown" to the allowed categories if it isn't already there
                if "Unknown" not in df[col].cat.categories:
                    df[col] = df[col].cat.add_categories("Unknown")

        #Deal with missing values in the road_code and district_code and municipality
        #When road_code and district_code and municipality are missing, we can assume that the site is not located on a road 
        #and not located in a district and not located in a municipality. Therefore we can fill these missing values with "Unknown"
        df = df.fillna({"road_code": "Unknown", "district_code": "Unknown", "municipality": "Unknown"})

         #Sort by group_col and time
        df = df.sort_values(by=self.group_cols + [self.time_col]).reset_index(drop=True)
        return df
    
    
    

    #Feature engineering 
    def _add_time_features(self, df):
        #Extracting time-based features
        hour = df[self.time_col].dt.hour
        day_of_week = df[self.time_col].dt.dayofweek
        month = df[self.time_col].dt.month
        df["year"] = df[self.time_col].dt.year
        df["is_weekend"] = (day_of_week >= 5).astype(int)  # 1 if weekend, 0 if weekday

        df['hour_sin   '] = np.sin(2 * np.pi * hour / 24)
        df['hour_cos'] = np.cos(2 * np.pi * hour / 24)

        df['day_sin'] = np.sin(2 * np.pi * day_of_week / 7)
        df['day_cos'] = np.cos(2 * np.pi * day_of_week / 7)

        df['month_sin'] = np.sin(2 * np.pi * month / 12)
        df['month_cos'] = np.cos(2 * np.pi * month / 12)
        return df
    
        



    #https://www.timeanddate.com/calendar/?year=2019&country=31 for calentar of holidays in Belgium
    def _add_holiday_features(self, df):
        #Public Holidays
        public_holidays = [
            # 2019 
            '2019-08-15', '2019-11-01', '2019-11-11', '2019-12-25',
            # 2020
            '2020-01-01', '2020-04-13', '2020-05-01', '2020-05-21', 
            '2020-06-01', '2020-07-21', '2020-08-15', '2020-11-01', 
            '2020-11-11', '2020-12-25',
            # 2021
            '2021-01-01', '2021-04-05', '2021-05-01', '2021-05-13', 
            '2021-05-24', '2021-07-21', '2021-08-15', '2021-11-01', 
            '2021-11-11', '2021-12-25',
            # 2022
            '2022-01-01', '2022-04-18', '2022-05-01', '2022-05-26', 
            '2022-06-06', '2022-07-21', '2022-08-15', '2022-11-01', 
            '2022-11-11', '2022-12-25',
            # 2023
            '2023-01-01', '2023-04-10', '2023-05-01', '2023-05-18', 
            '2023-05-29', '2023-07-21', '2023-08-15', '2023-11-01', 
            '2023-11-11', '2023-12-25',
            # 2024
            '2024-01-01', '2024-04-01', '2024-05-01', '2024-05-09', 
            '2024-05-20', '2024-07-21', '2024-08-15', '2024-11-01', 
            '2024-11-11', '2024-12-25',
            # 2025
            '2025-01-01', '2025-04-21', '2025-05-01', '2025-05-29',
            '2025-06-09', '2025-07-21', '2025-08-15', '2025-11-01',
            '2025-11-11', '2025-12-25',
            # 2026
            '2026-01-01', '2026-04-06', '2026-05-01', '2026-05-14',
            '2026-05-25', '2026-07-21', '2026-08-15', '2026-11-01',
            '2026-11-11', '2026-12-25'
        ]
        
        #Observances(People work, but evening behavior changes)
        observances = [
            '2019-10-31', '2019-12-06', 
            '2020-02-14', '2020-10-31', '2020-12-06',
            '2021-02-14', '2021-10-31', '2021-12-06',
            '2022-02-14', '2022-10-31', '2022-12-06',
            '2023-02-14', '2023-10-31', '2023-12-06',
            '2024-02-14', '2024-10-31', '2024-12-06',
            '2025-02-14','2025-10-31', '2025-12-06',
            '2026-02-14', '2026-10-31', '2026-12-06'
        ]
        
        
        #Flemish School Holidays (Based on European School Rules: All Saints (1wk), Christmas (2wks), Spring (1wk), Easter (2wks), Summer (8wks) from https://www.holidays-info.com/belgium/school-holidays/2019/)
        school_holidays_ranges = [
            # 2019
            ('2019-10-28', '2019-11-03'), # All Saints
            ('2019-12-23', '2020-01-05'), # Christmas
            # 2020
            ('2020-02-24', '2020-03-01'), # Spring 
            ('2020-04-06', '2020-04-19'), # Easter
            ('2020-07-01', '2020-08-31'), # Summer
            ('2020-11-02', '2020-11-08'), # All Saints
            ('2020-12-21', '2021-01-03'), # Christmas
            # 2021
            ('2021-02-15', '2021-02-21'), # Spring
            ('2021-04-05', '2021-04-18'), # Easter
            ('2021-07-01', '2021-08-31'), # Summer
            ('2021-11-01', '2021-11-07'), # All Saints
            ('2021-12-27', '2022-01-09'), # Christmas
            # 2022
            ('2022-02-28', '2022-03-06'), # Spring
            ('2022-04-04', '2022-04-17'), # Easter
            ('2022-07-01', '2022-08-31'), # Summer
            ('2022-10-31', '2022-11-06'), # All Saints
            ('2022-12-26', '2023-01-08'), # Christmas
            # 2023
            ('2023-02-20', '2023-02-26'), # Spring
            ('2023-04-03', '2023-04-16'), # Easter
            ('2023-07-01', '2023-08-31'), # Summer
            ('2023-10-30', '2023-11-05'), # All Saints
            ('2023-12-25', '2024-01-07'), # Christmas
            # 2024
            ('2024-02-12', '2024-02-18'), # Spring
            ('2024-04-01', '2024-04-14'), # Easter
            ('2024-07-01', '2024-08-31'), # Summer
            ('2024-10-28', '2024-11-03'), # All Saints
            ('2024-12-23', '2025-01-05'), # Christmas
            # 2025
            ('2025-03-03', '2025-03-09'), # Spring
            ('2025-04-07', '2025-04-21'), # Easter
            ('2025-07-01', '2025-08-31'), # Summer
            ('2025-10-27', '2025-11-02'), # All Saints
            ('2025-12-22', '2026-01-04'), # Christmas
            # 2026
            ('2026-02-16', '2026-02-22'), # Spring
            ('2026-04-06', '2026-04-19'), # Easter
            ('2026-07-01', '2026-08-31'), # Summer
            ('2026-11-02', '2026-11-08'), # All Saints
            ('2026-12-21', '2027-01-03')  # Christmas
        ]

    
        
        #pd.date_range: https://pandas.pydata.org/docs/reference/api/pandas.date_range.html
        school_holidays = []
        import pandas as pd 
        for start_date, end_date in school_holidays_ranges:
            school_holidays.extend(pd.date_range(start=start_date, end=end_date).strftime('%Y-%m-%d').tolist())
        
        #Strip the time away to easily match the dates
        date_str = df[self.time_col].dt.strftime('%Y-%m-%d')
        
        # Create binary features (1 or 0)
        df['is_public_holiday'] = date_str.isin(public_holidays).astype(int)
        df['is_observance'] = date_str.isin(observances).astype(int)
        df['is_school_holiday'] = date_str.isin(school_holidays).astype(int)
        
        return df


    #pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.shift.html  
    def _add_lag_features(self, df, lags=[1,2,3,24,168]):
        for lag in lags:
            df[f'lag_{lag}'] = df.groupby(self.group_cols)[self.target_col].shift(periods=lag)
        return df   

    #pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.rolling.html
    def _add_window_features(self, df, windows=[3, 6, 12, 24]):
        for window in windows:
            df[f'rolling_mean_{window}'] = df.groupby(self.group_cols)[self.target_col].rolling(window=window, min_periods=1,closed="left").mean().reset_index(level=self.group_cols, drop=True)
            df[f'rolling_sum_{window}'] = df.groupby(self.group_cols)[self.target_col].rolling(window=window, min_periods=1,closed="left").sum().reset_index(level=self.group_cols, drop=True)
            df[f'rolling_std_{window}'] = df.groupby(self.group_cols)[self.target_col].rolling(window=window, min_periods=1,closed="left").std().reset_index(level=self.group_cols, drop=True)
        return df


    #pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.expanding.html
    def _add_expanding_features(self, df):
        df[f'expanding_mean'] = df.groupby(self.group_cols)[self.target_col].expanding(min_periods=1,closed="left").mean().reset_index(level=self.group_cols, drop=True)
        df[f'expanding_sum'] = df.groupby(self.group_cols)[self.target_col].expanding(min_periods=1,closed="left").sum().reset_index(level=self.group_cols, drop=True)
        df[f'expanding_std'] = df.groupby(self.group_cols)[self.target_col].expanding(min_periods=1,closed="left").std().reset_index(level=self.group_cols, drop=True)
        return df

    def _add_expanding_features(self, df):
        # FIX: Replaced closed="left" with a .transform() shift to prevent data leakage and errors
        df['expanding_mean'] = df.groupby(self.group_cols)[self.target_col].transform(lambda x: x.shift(1).expanding(min_periods=1).mean())
        df['expanding_sum'] = df.groupby(self.group_cols)[self.target_col].transform(lambda x: x.shift(1).expanding(min_periods=1).sum())
        df['expanding_std'] = df.groupby(self.group_cols)[self.target_col].transform(lambda x: x.shift(1).expanding(min_periods=1).std() )
        return df

    def engineer_features(self, df):
        df = self._clean_sort(df)
        df = self._add_time_features(df)
        df = self._add_holiday_features(df)
        df = self._add_lag_features(df)
        df = self._add_window_features(df)
        df = self._add_expanding_features(df)
        #drop the initial rows that contain NaN values due to lag and rolling features
        df = df.dropna(subset=[f'lag_{lag}' for lag in [1, 2, 3, 24, 168]]).reset_index(drop=True)
        return df


