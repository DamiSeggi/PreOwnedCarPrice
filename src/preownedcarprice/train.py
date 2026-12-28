from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error


def train_and_evaluate(X, y):
    # Split data into training and validation sets:
    train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=0)
    
    # Define model
    car_price_model = DecisionTreeRegressor(random_state=1)
    
    # Train / Fit model
    car_price_model.fit(train_X, train_y)

    # Predict
    prediction = car_price_model.predict(val_X)

    # Evaluate MAE
    mae = mean_absolute_error(val_y, prediction)

    return val_y, prediction, mae

    

