import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ENGINEERED_NUM = ['DOY_SIN', 'DOY_COS', 'NEARBY_FIRES_SAME_DAY']         # numerical columns
ENGINEERED_FLAG = ['IS_WEEKEND', 'IS_JULY4_WINDOW', 'IS_NIGHT']          # 0/1 columns
ENGINEERED_CAT = ['FIRE_CLUSTER']                                        # categorical column

def add_engineered_features(train_df, other_df, n_clusters=6, random_state=585865,
                            all_fires_path='data/data_clean.parquet'):
    """
    Adds six engineered features (seven columns) to train_df and other_df (validation or test).
    The clusters are the only part that learns from data: they are fit on train_df only.
    The target column is never used.
    Returns: (train_df, other_df) as new DataFrames.
    """
    # Every cleaned fire, not only our 10% sample: needed to count the fires that happened near each other
    all_fires = pd.read_parquet(all_fires_path, columns=['DISCOVERY_DATE', 'LATITUDE', 'LONGITUDE'])

    def day_and_cell(df):
        """The day and the 1 x 1 degree grid cell (roughly 100 km wide) of each fire."""
        return pd.DataFrame({'day': df['DISCOVERY_DATE'].to_numpy(),
                             'lat': np.floor(df['LATITUDE'].to_numpy()),
                             'lon': np.floor(df['LONGITUDE'].to_numpy())})

    fires_per_cell = day_and_cell(all_fires).value_counts().rename('n').reset_index()

    def row_features(df):
        df = df.copy()
        date = df['DISCOVERY_DATE']

        # 1. Cyclic season: 31 December and 1 January end up next to each other
        angle = 2 * np.pi * df['DISCOVERY_DOY'] / 365.25
        df['DOY_SIN'], df['DOY_COS'] = np.sin(angle), np.cos(angle)

        # 2. Weekend (Saturday or Sunday)
        df['IS_WEEKEND'] = (date.dt.day_of_week >= 5).astype(int)

        # 3. Independence Day window (3-5 July)
        df['IS_JULY4_WINDOW'] = ((date.dt.month == 7) & date.dt.day.between(3, 5)).astype(int)

        # 4. Night (20:00-05:59); empty when the discovery time is unknown
        hour = pd.to_numeric(df['DISCOVERY_TIME'].str[:2], errors='coerce')
        df['IS_NIGHT'] = ((hour >= 20) | (hour < 6)).astype(float).where(hour.notna())

        # 5. Number of OTHER fires on the same day in the same grid cell
        counts = day_and_cell(df).merge(fires_per_cell, on=['day', 'lat', 'lon'], how='left')['n']
        df['NEARBY_FIRES_SAME_DAY'] = counts.fillna(1).to_numpy().astype(int) - 1
        return df

    train_df, other_df = row_features(train_df), row_features(other_df)

    # 6. Location + season cluster: scaler and K-Means are fit on the training set only
    cluster_cols = ['LATITUDE', 'LONGITUDE', 'DOY_SIN', 'DOY_COS']
    scaler = StandardScaler().fit(train_df[cluster_cols])
    kmeans = KMeans(n_clusters=n_clusters, n_init=5, random_state=random_state).fit(scaler.transform(train_df[cluster_cols]))
    # Numbered by size, so the numbers are the same as in the clustering section
    new_number = {old: new for new, old in enumerate(pd.Series(kmeans.labels_).value_counts().index, start=1)}
    for df in (train_df, other_df):
        labels = pd.Series(kmeans.predict(scaler.transform(df[cluster_cols])), index=df.index)
        df['FIRE_CLUSTER'] = 'Cluster ' + labels.map(new_number).astype(str)

    return train_df, other_df