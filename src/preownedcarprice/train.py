from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error

# Best value found with tune.py
MAX_LEAF_NODES = 100000


def train_model(train_X, train_y, max_leaf_nodes=MAX_LEAF_NODES):
    # Define and fit the model
    car_price_model = DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes, random_state=1)
    car_price_model.fit(train_X, train_y)
    return car_price_model


def get_mae(car_price_model, val_X, val_y):
    # Mean absolute error on the validation data
    predictions = car_price_model.predict(val_X)
    return mean_absolute_error(val_y, predictions)
