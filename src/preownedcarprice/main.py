import pandas as pd
from data_analysis import analyse_dataset
from data_preparation import get_features_and_target
from train import train_and_evaluate

# Load data from dataset
used_car_data = pd.read_csv("./vehicles.csv")

print("--------------------------------------------------------------")
print("--------------------------------------------------------------")
print("Dataset overview:")
# Analyse
analyse_dataset(used_car_data)

# Prepare
X, y = get_features_and_target(used_car_data)

# Train
real_price, prediction, mae = train_and_evaluate(X, y)

print("--------------------------------------------------------------")
print("--------------------------------------------------------------")
print("Mean absolute error (USD):")
print(mae)