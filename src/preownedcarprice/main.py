import pandas as pd
from data_analysis import analyse_dataset
from data_preparation import get_features_and_target

# Load data from dataset
used_car_data = pd.read_csv("./vehicles.csv")

# Analyse
analyse_dataset(used_car_data)

# Prepare
X, y = get_features_and_target(used_car_data)
