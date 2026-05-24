"""
Data dictionary and asset configuration management.

This module handles asset class organization, timeframe mappings for MetaTrader 5,
and dataset directory generation from JSON configuration files. It provides utilities
to map symbols and timeframes to their corresponding asset classes.
"""

import json


mt5_timeframe_dict = {
    'M1': 1,
    'M5': 5,
    'M15': 15,
    'M30': 30,
    'H1': 60,
    'H4': 240,
    'D1': 1440,
    'W1': 10080,
    'MN1': 43200
}


def find_asset_class(symbol, timeframe):
    dataset = f'{symbol}-{timeframe}'
    dataset_direc = gen_dataset_direc()
    for asset_class, datasets in dataset_direc.items():
        if dataset in datasets:
            return asset_class
    return None

def gen_dataset_direc(name='custom'):

    file_name = "asset_configs/assets_" + name + ".json"

    dataset_direc = {}
    with open(file_name, "r") as file:
        assets_chosen = json.load(file)
    for time_period, asset_classes in assets_chosen.items():
        suffix = f"-{time_period}"
        for asset_class, assets_list in asset_classes.items():
            dataset_direc.setdefault(asset_class, []).extend(f"{asset}{suffix}" for asset in assets_list)
            
    return dataset_direc


if __name__ == "__main__":

    dataset_direc = gen_dataset_direc()

    print(dataset_direc)