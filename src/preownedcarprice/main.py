import pandas as pd
from data_analysis import analyse_dataset

# Load data from dataset
used_car_data = pd.read_csv("./vehicles.csv")

# Analyse
analyse_dataset(used_car_data)
