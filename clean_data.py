import pandas as pd

df = pd.read_csv("Bengaluru_House_Data.csv")

df = df.drop('society', axis=1)
df = df.dropna()

df['bhk'] = df['size'].apply(lambda x: int(x.split(' ')[0]))

def convert_sqft_to_num(x):
    tokens = x.split('-')

    if len(tokens) == 2:
        return (float(tokens[0]) + float(tokens[1])) / 2

    try:
        return float(x)

    except:
        return None

# Apply conversion
df['total_sqft'] = df['total_sqft'].apply(convert_sqft_to_num)

# Remove rows that became None
df = df.dropna()

print("\nDataset Shape After Cleaning:")
print(df.shape)

print("\nNull Values in total_sqft:")
print(df['total_sqft'].isnull().sum())

print("\nSample total_sqft values:")
print(df['total_sqft'].head(10))
df['price_per_sqft'] = (df['price'] * 100000) / df['total_sqft']

print(df[['price','total_sqft','price_per_sqft']].head())

df.to_csv("cleaned_house_data.csv", index=False)

print("Cleaned dataset saved successfully!")
