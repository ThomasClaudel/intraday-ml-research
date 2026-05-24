"""
Custom loss functions and optimizers for imbalanced classification.

This module implements advanced loss functions designed for handling class imbalance:
- Symmetric and Asymmetric Focal Loss for adjusting focus on hard examples
- Symmetric and Asymmetric Focal Tversky Loss for precision/recall control
- VS (Vector Scaling) Loss for improved gradient flow
- Weighted variants for sample importance weighting
Also includes optimizer configurations for gradient boosting models (XGBoost, LightGBM).
"""

import torch
import torch.nn as nn
import torch.optim as optim
from libauc.losses import CompositionalAUCLoss
from libauc.optimizers import PDSCA
import lion_pytorch
import numpy as np
import xgboost as xgb
import lightgbm as lgb

class SymmetricFocalLoss(nn.Module):
    def __init__(self, delta=0.7, gamma=2.0):
        super(SymmetricFocalLoss, self).__init__()
        self.delta = delta
        self.gamma = gamma
    
    def forward(self, y_pred, y_true):
        epsilon = 1e-8
        y_pred = torch.clamp(y_pred, epsilon, 1.0 - epsilon)
        loss_pos = -self.delta * y_true * torch.pow((1-y_pred), (self.gamma)) * torch.log(y_pred)
        loss_neg = - (1-self.delta) * (1-y_true)*torch.pow(y_pred, (self.gamma)) * torch.log(1-y_pred)
        loss = torch.mean(loss_pos + loss_neg)
        return loss
    
    
class AsymmetricFocalLoss(nn.Module):
    def __init__(self, delta=0.7, gamma=2.0, rare_class=1):
        super(AsymmetricFocalLoss, self).__init__()
        self.delta = delta
        self.gamma = gamma
        self.rare_class = rare_class
    
    def forward(self, y_pred, y_true):
        epsilon = 1e-8
        y_pred = torch.clamp(y_pred, epsilon, 1.0 - epsilon)
        
        if self.rare_class == 1:
            loss_rare = -self.delta * y_true * torch.log(y_pred)
            loss_non_rare = -(1 - self.delta) * torch.pow(y_pred, self.gamma) * (1 - y_true) * torch.log(1 - y_pred)
        else:
            loss_rare = -self.delta * (1 - y_true) * torch.log(1 - y_pred)
            loss_non_rare = -(1 - self.delta) * y_true * torch.pow(1 - y_pred, self.gamma) * torch.log(y_pred)
        
        loss = torch.mean(loss_rare + loss_non_rare)
        
        return loss
    
    
class SymmetricFocalTverskyLoss(nn.Module):
    def __init__(self, delta=0.7, gamma=0.75):
        super(SymmetricFocalTverskyLoss, self).__init__()
        self.delta = delta
        self.gamma = gamma

    def forward(self, y_pred, y_true):
        epsilon = 1e-8
        y_pred = y_pred.view(-1)
        y_true = y_true.view(-1)
        
        
        # Class 1 
        true_pos = torch.sum(y_true * y_pred)
        false_neg = torch.sum(y_true * (1 - y_pred))
        false_pos = torch.sum((1 - y_true) * y_pred)
        tversky_index_1 = (true_pos + epsilon) / (true_pos + self.delta * false_pos + (self.delta-1) * false_neg + epsilon)

        # Class 0
        y_true = 1-y_true
        y_pred = 1-y_pred
        true_pos = torch.sum((y_true) * y_pred)
        false_neg = torch.sum(y_true * (1 - y_pred))
        false_pos = torch.sum((1 - y_true) * y_pred)        
        tversky_index_0 = (true_pos + epsilon) / (true_pos + self.delta * false_pos + (self.delta-1) * false_neg + epsilon)
        
        loss = torch.pow((1 - tversky_index_1), (1/self.gamma)) + torch.pow((1 - tversky_index_0), (1/self.gamma)) 
        
        return loss
    
    
class AsymmetricFocalTverskyLoss(nn.Module):
    def __init__(self, delta=0.7, gamma=0.75):
        super(AsymmetricFocalTverskyLoss, self).__init__()
        self.delta = delta
        self.gamma = gamma

    def forward(self, y_pred, y_true):
        epsilon = 1e-8
        y_pred = y_pred.view(-1)
        y_true = y_true.view(-1)
        
        
        # Class 1 
        true_pos = torch.sum(y_true * y_pred)
        false_neg = torch.sum(y_true * (1 - y_pred))
        false_pos = torch.sum((1 - y_true) * y_pred)
        tversky_index_1 = (true_pos + epsilon) / (true_pos + self.delta * false_pos + (self.delta-1) * false_neg + epsilon)

        # Class 0
        y_true = 1-y_true
        y_pred = 1-y_pred
        true_pos = torch.sum((y_true) * y_pred)
        false_neg = torch.sum(y_true * (1 - y_pred))
        false_pos = torch.sum((1 - y_true) * y_pred)        
        tversky_index_0 = (true_pos + epsilon) / (true_pos + self.delta * false_pos + (self.delta-1) * false_neg + epsilon)
        loss = torch.pow((1 - tversky_index_1), (1)) + torch.pow((1 - tversky_index_0), (1-self.gamma)) 
        
        return loss



class SymmetricUnifiedFocalLoss(nn.Module):
    def __init__(self, weight=0.5, delta=0.6, gamma=0.5):
        super(SymmetricUnifiedFocalLoss, self).__init__()
        self.weight = weight
        self.delta = delta
        self.gamma = gamma

        self.symmetric_focal_loss = SymmetricFocalLoss(delta=self.delta, gamma=self.gamma)
        self.symmetric_focal_tversky_loss = SymmetricFocalTverskyLoss(delta=self.delta, gamma=self.gamma)

    def forward(self, y_pred, y_true):
        focal_loss = self.symmetric_focal_loss(y_pred, y_true)
        focal_tversky_loss = self.symmetric_focal_tversky_loss(y_pred, y_true)
        unified_focal_loss = self.weight * focal_loss + (1 - self.weight) * focal_tversky_loss
        
        return unified_focal_loss

class AsymmetricUnifiedFocalLoss(nn.Module):
    def __init__(self, weight=0.5, delta=0.6, gamma=0.5):
        super(AsymmetricUnifiedFocalLoss, self).__init__()
        self.weight = weight
        self.delta = delta
        self.gamma = gamma

        self.asymmetric_focal_loss = AsymmetricFocalLoss(delta=self.delta, gamma=self.gamma)
        self.asymmetric_focal_tversky_loss = AsymmetricFocalTverskyLoss(delta=self.delta, gamma=self.gamma)

    def forward(self, y_pred, y_true):
        focal_loss = self.asymmetric_focal_loss(y_pred, y_true)
        focal_tversky_loss = self.asymmetric_focal_tversky_loss(y_pred, y_true)
        unified_focal_loss = self.weight * focal_loss + (1 - self.weight) * focal_tversky_loss
        
        return unified_focal_loss
    
    
    
# From the research paper https://arxiv.org/abs/2103.01550
# Essentially the same function as in the github https://github.com/orparask/VS-Loss, just slightly faster on cpu and doesn't have the 30 multiplier

class VSLoss(nn.Module):
    def __init__(self, omega_plus=1.0, omega_minus=1.0, iota_plus=0.0, iota_minus=0.0, delta_plus=1.0, delta_minus=1.0, reduction='mean'):
        super(VSLoss, self).__init__()
        self.omega_plus = omega_plus
        self.omega_minus = omega_minus
        self.iota_plus = iota_plus
        self.iota_minus = iota_minus
        self.delta_plus = delta_plus
        self.delta_minus = delta_minus
        self.reduction = reduction

    def forward(self, y_pred, y_true):
        y_true = 2 * y_true - 1
        y_pred = 2 * y_pred - 1

        omega_y = torch.where(y_true == 1, self.omega_plus, self.omega_minus)
        iota_y  = torch.where(y_true == 1, self.iota_plus, self.iota_minus)
        delta_y = torch.where(y_true == 1, self.delta_plus, self.delta_minus)
        
        loss = omega_y * torch.log(1 + torch.exp(iota_y) * torch.exp(-delta_y * y_true * y_pred))
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise ValueError("Reduction must be 'mean', 'sum', or 'none'")

    
# From the research paper https://arxiv.org/pdf/1805.07836
# This is the basic implementation without the trunacted term. q=1 results in MSE, q=0 results in BCE

class GeneralizedCrossEntropyLoss(nn.Module):
    def __init__(self, q=0.7):
        super(GeneralizedCrossEntropyLoss, self).__init__()
        self.q = q
        
    def forward(self, y_pred, y_true):
        y_pred = torch.clamp(y_pred, min=1e-7, max=1.0)
        
        term1 = y_true * (1-torch.pow(y_pred, self.q))/self.q
        term2 = (1-y_true) * (1-torch.pow((1-y_pred),self.q))/self.q
        loss = term1 + term2
        return loss.mean()
    
    
    
# Based on the github https://github.com/HanxunH/Active-Passive-Losses/blob/master/loss.py and
# the research paper https://arxiv.org/abs/2006.13554
    
class NormalizedFocalLoss(torch.nn.Module):
    def __init__(self, gamma=0, scale=1.0):
        super(NormalizedFocalLoss, self).__init__()
        self.gamma = gamma
        self.scale = scale

    def forward(self, y_pred, y_true):
        y_pred = torch.clamp(y_pred, min=1e-7, max=1.0)
        loss_1 = - y_true*torch.pow(1-y_pred, self.gamma)*torch.log(y_pred) 
        loss_0 = -(1-y_true)*torch.pow(y_pred, self.gamma)*torch.log(1-y_pred)
        loss = loss_0 + loss_1
        
        normalization_0 = -torch.pow(1-y_pred, self.gamma)*torch.log(y_pred) 
        normalization_1 = -torch.pow(y_pred, self.gamma)*torch.log(1-y_pred)
        normalization = normalization_1 + normalization_0
        normalized_loss = self.scale * loss/normalization
        
        return normalized_loss.mean()
    

class BNReverseCrossEntropy(torch.nn.Module):
    def __init__(self, scale=1.0):
        super(BNReverseCrossEntropy, self).__init__()
        self.scale = scale

    def forward(self, y_pred, y_true):
        y_pred = torch.clamp(y_pred, min=1e-7, max=1.0)
        y_true_reverse = torch.clamp(1-y_true, min=1e-4, max=1.0)
        y_true = torch.clamp(y_true, min=1e-4, max=1.0)
        loss_1 = torch.sum(-y_pred * torch.log(y_true), dim=1)
        loss_0 = torch.sum(-(1-y_pred) * torch.log(y_true_reverse), dim=1)
        loss = (loss_0 + loss_1)/2
        return self.scale * loss.mean()/len(y_pred)
   
    
class ActivePassiveLoss(torch.nn.Module):
    def __init__(self, alpha=1.0, beta=0.215):
        super(ActivePassiveLoss, self).__init__()
        self.nfl = NormalizedFocalLoss(alpha)
        self.rce = BNReverseCrossEntropy(beta)

    def forward(self, y_pred, y_true):
        loss0 = self.nfl(y_pred, y_true)
        loss1 = self.rce(y_pred, y_true)
        loss = loss0 + loss1
        return loss
    
    
    
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.linear = nn.Linear(1, 1)  # Single-layer perceptron

    def forward(self, x):
        return torch.sigmoid(self.linear(x))  # Apply sigmoid to get probabilities


def simple_run(model, criterion, optimizer):
    x_input = torch.rand(32, 1)
    y_true = torch.randint(0, 2, (32, 1), dtype=torch.float32)

    for _ in range(5):
        y_pred = model(x_input)
        loss = criterion(y_pred, y_true)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    
    pass
    
    
# EVERYTHING REGARDING META MODEL LOSSES


def focal_loss_lgb(y_pred, dtrain, alpha=0.25, gamma=2.0):
    y_true = dtrain.get_label() if hasattr(dtrain, "get_label") else dtrain
    weight = dtrain.get_weight() if hasattr(dtrain, "get_weight") else np.ones_like(y_true)
    p = 1.0 / (1.0 + np.exp(-y_pred))
    grad = weight * alpha * ((1 - p) ** gamma) * (p - y_true)
    hess = weight * alpha * ((1 - p) ** gamma) * p * (1 - p) * (gamma * (1 - p) * np.log(p + 1e-8) + 1)
    return grad, hess

def exponential_loss_lgb(y_pred, dtrain):
    y_true = dtrain.get_label() if hasattr(dtrain, "get_label") else dtrain
    weight = dtrain.get_weight() if hasattr(dtrain, "get_weight") else np.ones_like(y_true)
    y_true_trans = 2 * y_true - 1
    f = y_pred
    exp_component = np.exp(-y_true_trans * f)
    grad = weight * (-y_true_trans * exp_component)
    hess = weight * exp_component
    return grad, hess

def hinge_loss_lgb(y_pred, dtrain, delta=1.0):
    y_true = dtrain.get_label() if hasattr(dtrain, "get_label") else dtrain
    weight = dtrain.get_weight() if hasattr(dtrain, "get_weight") else np.ones_like(y_true)
    y_true_trans = 2 * y_true - 1
    f = y_pred
    margin = y_true_trans * f
    grad = weight * np.where(margin < delta, -y_true_trans * (delta - margin), 0)
    hess = weight * np.where(margin < delta, 1.0, 0)
    return grad, hess

def exponential_loss_xgb(y_pred, dtrain):
    y_true = dtrain.get_label() if hasattr(dtrain, "get_label") else dtrain
    weight = dtrain.get_weight() if hasattr(dtrain, "get_weight") else np.ones_like(y_true)
    y_trans = 2 * y_true - 1
    exp_term = np.exp(-y_trans * y_pred)
    grad = weight * (-y_trans * exp_term)
    hess = weight * exp_term
    return grad, hess

def focal_loss_xgb(y_pred, dtrain, alpha=0.25, gamma=2.0):
    y_true = dtrain.get_label() if hasattr(dtrain, "get_label") else dtrain
    weight = dtrain.get_weight() if hasattr(dtrain, "get_weight") else np.ones_like(y_true)
    p = 1.0 / (1.0 + np.exp(-y_pred))
    grad = weight * (p - y_true) * (alpha * np.power(1 - p, gamma))
    hess = weight * alpha * np.power(1 - p, gamma) * p * (1 - p) * (gamma * (y_true - p) / (1 - p) + 1)
    return grad, hess


def custom_xgb_run(train_x, train_y, train_weights, config):
    loss_function_map = {
    'BCE': 'binary:logistic',
    'Focal': lambda preds, dtrain: focal_loss_xgb(preds, dtrain, alpha=0.25, gamma=2.0),
    'Exp': exponential_loss_xgb,
    'Hinge': 'binary:hinge'
    }


    params = {
        'objective': loss_function_map.get(config['loss_function']),
        'learning_rate': config['learning_rate'],
        'max_depth': config['depth'],
        'min_child_weight': config['min_child_weight'],
        'n_estimators': config['iterations']
    }

    train_data = xgb.DMatrix(train_x, label=train_y, weight=train_weights)
    model = xgb.train(params, train_data, num_boost_round=config['iterations'], obj=loss_function_map.get(config['loss_function']))

    return model

def custom_lgbm_run(train_x, train_y, train_weights, config):
    params = {
            'objective': loss_function_map.get(config['loss_function']),  
            'learning_rate': config['learning_rate'],
            'max_depth': config['depth'],
            'num_leaves': config['nr_leaves'],
        }

    train_data = lgb.Dataset(
        train_x,
        label=train_y,
        weight=train_weights,
    )

    loss_function_map = {
        'BCE': 'binary',
        'Focal': lambda preds, dtrain: focal_loss_lgb(preds, dtrain, alpha=0.25, gamma=2.0),
        'Exp': lambda preds, dtrain: exponential_loss_lgb(preds, dtrain),
        'Hinge': lambda preds, dtrain: hinge_loss_lgb(preds, dtrain, delta=1.0)
    }

    custom_obj = loss_function_map.get(config['loss_function'])

    model = lgb.train(
        params,
        train_data,
        num_boost_round=config['iterations'],
        fobj=custom_obj
    )

    return model


if __name__ == "__main__":
    
    model = SimpleModel()
    
    # criterion = torch.nn.BCELoss()
    # criterion = SymmetricUnifiedFocalLoss(weight=0.5, delta=0.6, gamma=0.5)
    # criterion = VSLoss()
    # criterion = GeneralizedCrossEntropyLoss()
    # criterion = ActivePassiveLoss()
    # criterion = CompositionalAUCLoss(device='cpu')
    
    
    # optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    # optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2, amsgrad=True)
    # optimizer = lion_pytorch.Lion(model.parameters(), lr=1e-3, weight_decay=1e-2, decoupled_weight_decay=True)
    # optimizer = PDSCA(model.parameters(), loss_fn=criterion, lr=1e-3, weight_decay=1e-2, device='cpu')
    
    simple_run(model, criterion, optimizer)
    