import pandas as pd

# features = ["region", "year", "manufacturer", "model", "condition", "cylinders", "fuel", "odometer", "title_status", "transmission", "drive", "type", "paint_color", "seller_type"]
features = ["year", "odometer"]


# Load data from dataset
def load_data():
    return pd.read_csv("./vehicles.csv")


# Return features and target
def get_features_and_target(used_car_data):
    used_car_data = used_car_data[(used_car_data.price > 500) & (used_car_data.price < 1000000)]
    X = used_car_data[features]
    y = used_car_data["price"]
    return X, y