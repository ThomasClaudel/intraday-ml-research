"""
STEP 2: Feature Selection

This script applies multiple feature selection methods to reduce dimensionality and identify
the most predictive technical indicators for each asset. It includes:
- Filter methods (Pearson, ANOVA, Mutual Information, mRMR)
- Embedded methods (MLP, LightGBM, XGBoost, Random Forest feature importance)
- Wrapper methods (Genetic Algorithm, PSO, Simulated Annealing, RFE)
Results are saved as JSON mapping assets to their top-K features for each method,
enabling comparison of feature selection strategies in the prediction models.
"""

import os
import json
import numpy as np
import time
import matplotlib.pyplot as plt
from collections import Counter
from helpers.data_dictionary import gen_dataset_direc, find_asset_class
from helpers.fs_methods import *
import time

def create_results_dictionary(timestamp, ks, i_methods, e_methods, w_methods, base_models, broker='tickmill', name='final'):
            
    results = {'i': {}, 'e': {}, 'w': {}}
    
    for i_method in i_methods:
        results['i'][i_method] = {}
        for num in ks:
            results['i'][i_method][num] = []
    
    for e_method in e_methods:
        results['e'][e_method] = {}
        for num in ks:
            results['e'][e_method][num] = []
            
    for w_method in w_methods:
        results['w'][w_method] = {}
        for base_model in base_models:
            results['w'][w_method][base_model] = {}
            for num in ks:
                results['w'][w_method][base_model][num] = []
                
    dataset_direc = gen_dataset_direc(name)
    data_files = []

    for dataset_list in dataset_direc:
        for dataset_name in dataset_direc[dataset_list]:
            symbol, timeframe = dataset_name.split('-')[0], dataset_name.split('-')[1]
            data_files.append(f'{symbol}_{timeframe}')
    
    final_dictionary = {key: results for key in data_files}

    with open(f'data/processed_data/{broker}/fs_results_{timestamp}.json', 'w') as json_file:
        json.dump(final_dictionary, json_file)
    
    store_actual_names(timestamp, broker)
    pass
                
                

def entire_loop(timestamp, ks, i_methods, e_methods, w_methods, base_models, broker='tickmill'):

    with open(f'data/processed_data/{broker}/fs_results_{timestamp}.json', 'r') as json_file:
        results = json.load(json_file)
    
    assets = list(results.keys())
    
    for asset in assets:
        asset_class = find_asset_class(asset.split('_')[0], asset.split('_')[1])
        X = np.load(f'data/processed_data/{broker}/{asset}_X_train_{timestamp}.npy')
        y = np.load(f'data/processed_data/{broker}/{asset}_y_train_{timestamp}.npy')
        w = np.load(f'data/processed_data/{broker}/{asset}_w_train_{timestamp}.npy')
        X = X.astype('float32')
        y = y.astype('float32')
        w = w.astype('float32')
        before_string = "; completed in"
        for k in ks:
            tot_time = 0
            for i_method in i_methods:
                start = time.time()
                func = globals()[i_method]
                results[asset]['i'][i_method][str(k)] = func(X, y, k)
                last_string = f"{int(time.time() - start)} seconds"
                print(f'{asset:12} {str("i"):2} {i_method:12} {k:2} {before_string:15} {last_string:12}')
                tot_time += time.time() - start
            for e_method in e_methods:
                start = time.time()
                func = globals()[e_method]
                results[asset]['e'][e_method][str(k)] = func(X, y, w, k)
                last_string = f"{int(time.time() - start)} seconds"
                print(f'{asset:12} {str("e"):2} {e_method:12} {k:2} {before_string:15} {last_string:12}')
                tot_time += time.time() - start
            for w_method in w_methods:
                func = globals()[w_method]
                for model_name in base_models:
                    start = time.time()
                    results[asset]['w'][w_method][model_name][str(k)] = func(X, y, k, model_name)
                    last_string = f"{int(time.time() - start)} seconds"
                    print(f'{asset:12} {str("w"):2} {w_method:7} {model_name:4} {k:2} {before_string:15} {last_string:12}')
                    tot_time += time.time() - start
                        
                
            with open(f'data/processed_data/{broker}/fs_results_{timestamp}.json', 'w') as json_file:
                json.dump(results, json_file)
            print(tot_time, 'seconds')
                
    return results


def replace_indices_with_names(data, column_names):
    if isinstance(data, dict):
        return {key: replace_indices_with_names(value, column_names) for key, value in data.items()}
    elif isinstance(data, list):
        return [column_names[int(index)] for index in data]
    else:
        print('Something went wrong')
        return data
    
def store_actual_names(timestamp, broker):
    with open(f'data/processed_data/{broker}/column_names_{timestamp}.json', 'r') as f:
        column_names = json.load(f)
    
    with open(f'data/processed_data/{broker}/fs_results_{timestamp}.json', 'r') as json_file:
        features_dict = json.load(json_file)
    
    new_features_dict = replace_indices_with_names(features_dict, column_names)
    
    with open(f'data/processed_data/{broker}/fs_results_names_{timestamp}.json', 'w') as rn:
        json.dump(new_features_dict , rn)

    pass


def count_all_features(d):
    counter = Counter()
    if isinstance(d, dict):
        for v in d.values():
            counter.update(count_all_features(v))
    elif isinstance(d, list):
        counter.update(d)
    return counter

def count_specific_features(d):
    counter = Counter()
    if isinstance(d, dict):
        for key, value in d.items():
            asset, timeframe = key.split('_')
            if timeframe == '15':
                for category, value in value.items():
                    if category != 'i':
                        if category == 'i' or category == 'e':
                            for method, value in value.items():
                                for nfeatures, value in value.items():
                                    counter.update(value)
                        elif category == 'w':
                            for method, value in value.items():
                                for model, value in value.items():
                                    for nfeatures, value in value.items():
                                        counter.update(value)
                        
    return counter


def count_feature_occurences(timestamp, specific=False, broker='tickmill'):
    
    with open(f'data/processed_data/{broker}/fs_results_names_{timestamp}.json', 'r') as rn:
        data = json.load(rn)
    
    if specific:    
        feature_counter = count_specific_features(data)
    else:
        feature_counter = count_all_features(data)
    sorted_features = feature_counter.most_common()
    features, counts = zip(*sorted_features)
    plt.figure(figsize=(10, 6))
    plt.bar(features, counts)
    plt.xlabel('Features')
    plt.ylabel('Count')
    plt.title('Feature Frequency Count')
    plt.xticks(rotation=90)
    plt.show()




if __name__ == "__main__":

    ks = [5,10,15]
    i_methods = ['pc_', 'anova_', 'mi_', 'mrmr_']
    e_methods = ['lightgbm_', 'mlp_', 'xgboost_', 'rf_']
    w_methods = ['ga_', 'pso_', 'sa_', 'rfe_']
    base_models = ['LGBM', 'XGB', 'RF', 'SVM']

    timestamp = int(time.time())
    # step 1
    #create_results_dictionary(timestamp, ks, i_methods, e_methods, w_methods, base_models)

    # step 2
    entire_loop(timestamp, ks, i_methods, e_methods, w_methods, base_models)

    #count_feature_occurences