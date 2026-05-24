"""
Feature selection methods for machine learning models.

This module implements various feature selection techniques including:
- Filter methods: Pearson correlation (pc_), ANOVA (anova_), mutual information (mi_), mRMR
- Embedded methods: MLP, LightGBM, XGBoost, Random Forest importance
- Wrapper methods: Genetic Algorithm (ga_), Particle Swarm Optimization (pso_), 
  Simulated Annealing (sa_), Recursive Feature Elimination (rfe_)
All methods use GPU acceleration where available (cuML).
"""

import numpy as np
import pandas as pd
import os
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.feature_selection import mutual_info_classif
import pymrmr
import lightgbm as lgb
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from sklearn.metrics import roc_auc_score
import warnings
import sys
import contextlib
import time
from cuml.ensemble import RandomForestClassifier as cuRF
import cupy as cp

os.environ['PYTHONWARNINGS'] = 'ignore'

@contextlib.contextmanager
def suppress_output():
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = devnull
        sys.stderr = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            
            
class suppress_stdout_stderr:
    def __enter__(self):
        # Save the current file descriptors for stdout and stderr
        self.old_stdout = sys.stdout
        self.old_stderr = sys.stderr
        self.saved_stdout_fd = os.dup(1)
        self.saved_stderr_fd = os.dup(2)
        
        # Redirect stdout and stderr to devnull
        self.devnull = open(os.devnull, 'w')
        os.dup2(self.devnull.fileno(), 1)
        os.dup2(self.devnull.fileno(), 2)

    def __exit__(self, exc_type, exc_value, traceback):
        # Revert stdout and stderr back to their original file descriptors
        os.dup2(self.saved_stdout_fd, 1)
        os.dup2(self.saved_stderr_fd, 2)
        
        # Close the file descriptors
        os.close(self.saved_stdout_fd)
        os.close(self.saved_stderr_fd)
        self.devnull.close()
        
        # Restore sys.stdout and sys.stderr
        sys.stdout = self.old_stdout
        sys.stderr = self.old_stderr
            
            
# Step 1: Filter-based methods

def pc_(X, y, k):
    df = pd.DataFrame(X, columns=[f'{i}' for i in range(X.shape[1])])
    df['target'] = y
    correlations = df.corr()['target'].drop('target')
    top_features = correlations.abs().nlargest(k).index.tolist()
    return top_features

def anova_(X, y, k):
    selector = SelectKBest(score_func=f_classif, k=k)
    selector.fit(X, y)
    top_indices = selector.get_support(indices=True)
    top_features = [f'{i}' for i in top_indices]
    return top_features

def mi_(X, y, k):
    selector = SelectKBest(score_func=mutual_info_classif, k=k)
    selector.fit(X, y)
    top_indices = selector.get_support(indices=True)
    top_features = [f'{i}' for i in top_indices]
    return top_features

def mrmr_(X, y, k):
    df = pd.DataFrame(X, columns=[f'{i}' for i in range(X.shape[1])])
    df['target'] = y
    with suppress_stdout_stderr():
        top_features = pymrmr.mRMR(df, 'MIQ', k,)
    return top_features

# Step 2: Embedded-based methods 

def mlp_(X, y, w, k):
    from sklearn.neural_network import MLPClassifier
    feature_names = [f'{i}' for i in range(X.shape[1])]
    mlp = MLPClassifier(hidden_layer_sizes=(50,), max_iter=1000, random_state=42,)
    mlp.fit(X, y, sample_weight=w)
    importances = np.abs(mlp.coefs_[0]).sum(axis=1)
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values(by='importance', ascending=False)
    top_features = feature_importance_df['feature'].head(k).tolist()
    return top_features

def lightgbm_(X, y, w, k):
    feature_names = [f'{i}' for i in range(X.shape[1])]
    d_train = lgb.Dataset(X, label=y, weight=w, feature_name=feature_names)
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'verbosity': -1
    }
    model = lgb.train(params, d_train, num_boost_round=100)
    importances = model.feature_importance(importance_type='gain')
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values(by='importance', ascending=False)
    top_features = feature_importance_df['feature'].head(k).tolist()
    return top_features

def xgboost_(X, y, w, k):
    import xgboost as xgb
    feature_names = [f'{i}' for i in range(X.shape[1])]
    d_train = xgb.DMatrix(X, label=y, weight=w, feature_names=feature_names)
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'verbosity': 0
    }
    model = xgb.train(params, d_train, num_boost_round=100)
    importances = model.get_score(importance_type='gain')
    feature_importance_df = pd.DataFrame({
        'feature': list(importances.keys()),
        'importance': list(importances.values())
    }).sort_values(by='importance', ascending=False)
    top_features = feature_importance_df['feature'].head(k).tolist()
    return top_features

def rf_(X, y, w, k):
    from sklearn.ensemble import RandomForestClassifier
    feature_names = [f'{i}' for i in range(X.shape[1])]
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X, y, sample_weight=w)
    importances = rf_model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values(by='importance', ascending=False)
    top_features = feature_importance_df['feature'].head(k).tolist()
    return top_features


# Step 3: Wrapper-based methods

warnings.filterwarnings("ignore", message=".*delay_after_gen.*")

def ga_(X, y, k, model_name):
    import pygad
    from sklearn.calibration import CalibratedClassifierCV
    split_index_1 = int(len(X) * 0.80)
    X_train, X_test = X[:split_index_1], X[split_index_1:] 
    y_train, y_test = y[:split_index_1], y[split_index_1:]    
    def fitness_func(ga_instance, solution, solution_idx):
        selected_features = np.where(solution == 1)[0]
        num_selected_features = len(selected_features)
        if num_selected_features == 0:
            return 0
        penalty = abs(num_selected_features - k) * 0.3
        X_train_selected = X_train[:, selected_features]
        X_test_selected = X_test[:, selected_features]
        model = create_model(model_name)
        
        if model_name == 'SVM':
            calibrated_model = CalibratedClassifierCV(model, method='sigmoid')
            calibrated_model.fit(X_train_selected, y_train)
            y_pred_proba = calibrated_model.predict_proba(X_test_selected)[:, 1]
            auc = roc_auc_score(y_test, y_pred_proba)
            fitness = auc - penalty
            
        else:
            model.fit(X_train_selected, y_train)
            y_pred_proba = model.predict_proba(X_test_selected)[:, 1]
            auc = roc_auc_score(y_test, y_pred_proba)
            fitness = auc - penalty
        
        return fitness
    if model_name == 'SVM':
        population_size = 25 #60 
        generations = 40 #70
    elif model_name == 'RF':
        population_size = 35 #60 
        generations = 50 #70
    else:
        population_size = 60 #60 
        generations = 70 #70
    ga_instance = pygad.GA(
        num_generations=generations,
        num_parents_mating=int(0.5*population_size),
        fitness_func=fitness_func,
        sol_per_pop=population_size,
        num_genes=X_train.shape[1],
        gene_type=int,
        init_range_low=0,
        init_range_high=2,
        parent_selection_type="tournament",
        keep_parents=int(0.1*population_size),
        crossover_type="two_points",
        mutation_type="random",
        crossover_probability= 0.6,
        mutation_probability= 0.05,
        )
            
    ga_instance.run()
    solution, solution_fitness, solution_idx = ga_instance.best_solution()
    selected_features = np.where(solution == 1)[0]
    selected_features = [str(i) for i in selected_features]
    return selected_features
            
def pso_(X, y, k, model_name):
    from pyswarm import pso
    if model_name == 'SVM':
        swarmsize = 8
        maxiter = 15
    elif model_name == 'RF':
        swarmsize = 20
        maxiter = 35        
    else:
        swarmsize = 30 #30
        maxiter = 60 #60
    
    split_index = int(len(X) * 0.8)
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]
    
    def objective_function(selected_features):
        selected_indices = [i for i in range(len(selected_features)) if selected_features[i] >= 0.5]
        if len(selected_indices) < k:
            return 1.0
        X_train_selected = X_train[:, selected_indices]
        X_test_selected = X_test[:, selected_indices]
        model = create_model(model_name, gpu=True)
        
        
        if model_name == 'SVM':
            from sklearn.calibration import CalibratedClassifierCV
            calibrated_model = CalibratedClassifierCV(model, method='sigmoid')
            calibrated_model.fit(X_train_selected, y_train)
            y_pred_proba = calibrated_model.predict_proba(X_test_selected)[:, 1]

        else:
            model.fit(X_train_selected, y_train)
            y_pred_proba = model.predict_proba(X_test_selected)[:, 1]
        
        auc = roc_auc_score(y_test, y_pred_proba)

        return -auc
    
    dim = X.shape[1]
    lb = [0] * dim
    ub = [1] * dim
    with suppress_output():
        best_features, best_accuracy = pso(objective_function, lb, ub, swarmsize=swarmsize, maxiter=maxiter)

    feature_importance = [(i, f) for i, f in enumerate(best_features)]
    feature_importance.sort(key=lambda x: x[1], reverse=True)
    selected_feature_indices = [f'{i}' for i, f in feature_importance[:k]]
    return selected_feature_indices # -best_accuracy

def sa_(X, y, k, model_name):
    cooling_rate=0.994
    initial_temperature=0.1
    n_iterations = 180 #1000
    split_index = int(len(X) * 0.8)
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]
    n_features = X_train.shape[1]
    current_solution = np.zeros(n_features, dtype=int)
    ones_indices = np.random.choice(n_features, k, replace=False)
    current_solution[ones_indices] = 1     
    current_score = evaluate_solution(X_train, y_train, X_test, y_test, current_solution, model_name)
    best_solution = current_solution.copy()
    best_score = current_score
    temperature = initial_temperature
    for iteration in range(n_iterations):
        neighbor_solution = current_solution.copy()
        ones_indices = np.where(neighbor_solution == 1)[0]
        zeros_indices = np.where(neighbor_solution == 0)[0]
        one_to_zero_index = np.random.choice(ones_indices)
        zero_to_one_index = np.random.choice(zeros_indices)
        neighbor_solution[one_to_zero_index] = 0
        neighbor_solution[zero_to_one_index] = 1
        
        neighbor_score = evaluate_solution(X_train, y_train, X_test, y_test, neighbor_solution, model_name)
        delta_score = neighbor_score - current_score
        acceptance_probability = np.exp(delta_score / temperature) if delta_score < 0 else 1.0
        if acceptance_probability > np.random.rand():
            current_solution = neighbor_solution
            current_score = neighbor_score
            if current_score > best_score:
                best_solution = current_solution.copy()
                best_score = current_score

        temperature *= cooling_rate
        
    selected_features = np.where(best_solution == 1)[0]
    selected_features = [str(i) for i in selected_features]
    return selected_features

def evaluate_solution(X_train, y_train, X_test, y_test, solution, model_name):
    
    model = create_model(model_name)
    selected_features = np.where(solution == 1)[0]
    if len(selected_features) == 0:
        return 0
    
    if model_name == 'SVM':
        calibrated_model = CalibratedClassifierCV(model, method='sigmoid')
        calibrated_model.fit(X_train[:, selected_features], y_train)
        y_pred_proba = calibrated_model.predict_proba(X_test[:, selected_features])[:, 1]

    else:
        model.fit(X_train[:, selected_features], y_train)
        y_pred_proba = model.predict_proba(X_test[:, selected_features])[:, 1]

    return roc_auc_score(y_test, y_pred_proba)

def rfe_(X, y, k, model_name):
    from sklearn.feature_selection import RFE
    model = create_model(model_name)
    selector = RFE(model, n_features_to_select=k)
    selector = selector.fit(X, y)
    selected_indices = selector.support_
    top_features = [f'{i}' for i in range(X.shape[1]) if selected_indices[i]]
    return top_features


def create_model(model_name, gpu=False):
    if model_name == 'LGBM':
        model = lgb.LGBMClassifier(n_estimators=100, random_state=42, verbose=-1)
    elif model_name == 'XGB':
        model = xgb.XGBClassifier(n_estimators=100, eval_metric='logloss', random_state=42)
    elif model_name == 'RF':
        if gpu:
            model = cuRF(n_estimators=100)
        else:
            model = RandomForestClassifier(n_estimators=100, random_state=42,n_jobs=-1)
    elif model_name == 'SVM':
        model = LinearSVC(dual=False)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return model


if __name__ == "__main__":
    X = np.load('input_and_label_data/BTCUSD_5_X_train.npy') 
    y = np.load('input_and_label_data/BTCUSD_5_y_train.npy')
    X_reduced = X[:, :-100]
    
    k = 10
    model_name = 'RF'
    start = time.time()
    print(pso_(X, y, k, model_name))
    print(time.time()-start)












