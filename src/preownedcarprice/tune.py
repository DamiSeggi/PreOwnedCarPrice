import pandas as pd
from sklearn.model_selection import train_test_split

from data_preparation import get_features_and_target
from train import get_mae, train_model

LEAF_NODE_OPTIONS = [100, 1000, 10000, 50000, 100000]


def find_best_leaf_nodes(train_X, val_X, train_y, val_y):
    best_leaf_nodes = None
    best_mae = None

    for max_leaf_nodes in LEAF_NODE_OPTIONS:
        model = train_model(train_X, train_y, max_leaf_nodes)
        mae = get_mae(model, val_X, val_y)
        print(f"max_leaf_nodes: {max_leaf_nodes}, MAE: {mae:.2f}")

        if best_mae is None or mae < best_mae:
            best_mae = mae
            best_leaf_nodes = max_leaf_nodes

    return best_leaf_nodes


if __name__ == "__main__":
    # Load and prepare data
    used_car_data = pd.read_csv("./vehicles.csv")
    X, y = get_features_and_target(used_car_data)
    train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=0)

    best_leaf_nodes = find_best_leaf_nodes(train_X, val_X, train_y, val_y)
    print("Best max_leaf_nodes:")
    print(best_leaf_nodes)
