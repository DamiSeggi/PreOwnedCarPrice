from data_preparation import load_data


# Analysing the data
def analyse_dataset(used_car_data):
    print("")
    print("- Columns:")
    print(used_car_data.columns)
    print("----------------------------")
    print("- Summary statistics:")
    print(used_car_data.describe())
    print("----------------------------")
    print("- First 5 rows:")
    print(used_car_data.head())
    print("")


if __name__ == "__main__":
    # Load data from dataset
    used_car_data = load_data()

    print("Dataset overview:")
    analyse_dataset(used_car_data)
