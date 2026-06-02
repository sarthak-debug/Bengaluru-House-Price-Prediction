import pandas as pd

df = pd.read_csv("house_price_final.csv")

print("Before:", df.shape)

df = df[~(df.total_sqft / df.bhk < 300)]

print("After:", df.shape)
import numpy as np

def remove_pps_outliers(df):
    df_out = pd.DataFrame()

    for key, subdf in df.groupby('location'):
        m = np.mean(subdf.price_per_sqft)
        st = np.std(subdf.price_per_sqft)

        reduced_df = subdf[
            (subdf.price_per_sqft > (m - st))
            &
            (subdf.price_per_sqft <= (m + st))
        ]

        df_out = pd.concat([df_out, reduced_df], ignore_index=True)

    return df_out

df = remove_pps_outliers(df)

print("After price_per_sqft cleaning:")
print(df.shape)
df.to_csv("house_price_ml_ready.csv", index=False)

print("ML Ready Dataset Saved!")