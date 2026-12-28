import pandas as pd
from sklearn.model_selection import train_test_split
from data_preparation import get_features_and_target
from train import get_mae, train_model

# Load data from dataset
used_car_data = pd.read_csv("./vehicles.csv")

# Prepare features and target
X, y = get_features_and_target(used_car_data)

# Split into training and validation data
train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=0)

# Train and evaluate the model
model = train_model(train_X, train_y)
mae = get_mae(model, val_X, val_y)

print("")
print("Mean absolute error (USD):")
print(mae)
print("")