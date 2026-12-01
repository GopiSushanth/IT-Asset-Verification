import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data():

    data = pd.read_csv("data/asset_data.csv")

    print("\nOriginal Dataset:")
    print(data.head())

    print("\nDataset Shape:")
    print(data.shape)

    print("\nMissing Values:")
    print(data.isnull().sum())

    data = data.dropna()

    data = data.drop(columns=["Asset_ID"])

    categorical_columns = [
        "Device_Type",
        "Storage_Type",
        "Wipe_Method",
        "Verification_Status"
    ]

    data = pd.get_dummies(
        data,
        columns=categorical_columns,
        dtype=int
    )

    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(data)

    processed_data = pd.DataFrame(
        scaled_data,
        columns=data.columns
    )

    print("\nProcessed Data:")
    print(processed_data.head())

    return processed_data