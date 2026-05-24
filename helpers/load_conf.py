"""
Model configuration loader for neural network training.

This module instantiates neural network models, loss functions, optimizers, and learning
rate schedulers based on configuration dictionaries. It handles dynamic kernel size
adjustments for CNN architectures and supports various loss functions (BCE, VS Loss)
with optional weighted variants. Uses Lion optimizer with configurable schedulers.
"""

from helpers.architectures import GRU, LSTM, CNN_1D_LSTM, TCN
from helpers.losses_optimizers import VSLoss
import lion_pytorch
import torch


def load_configuration(config):
    if config['loss_name'] == 'BCE':
        if config.get('weighted_loss'):
            criterion = torch.nn.BCELoss(reduction='none')
        else:
            criterion = torch.nn.BCELoss()
    elif config['loss_name'] == 'VS':
        if config.get('weighted_loss'):
            criterion = VSLoss(reduction='none')
        else:
            criterion = VSLoss()
    
    kernel_size_1d = config['kernel_size_1d']

    if config['architecture']=='CNN_1D_LSTM':
        if config['num_features']<6 or config['window_size']<6:
            if config['num_features']<4 or config['window_size']<4:
                kernel_size_1d = 1
            else:
                if config['kernel_size_1d']==3:
                    kernel_size_1d = 2
                else:
                    kernel_size_1d = config['kernel_size_1d']
        else:
            kernel_size_1d = config['kernel_size_1d']
    elif config['architecture']=='TCN':
        if config['kernel_size_1d']==1:
            kernel_size_1d = 2
        else:
            kernel_size_1d = config['kernel_size_1d']
            
    if config['architecture'] == 'GRU':
        model = GRU(num_features=config['num_features'], recurrent_units=int(config['rec_den_units']), recurrent_depth=int(config['rec_den_depth']), dropout=config['dropout'])
    elif config['architecture'] == 'LSTM':
        model = LSTM(num_features=config['num_features'], recurrent_units=int(config['rec_den_units']), recurrent_depth=int(config['rec_den_depth']), dropout=config['dropout'])
    elif config['architecture'] == 'CNN_1D_LSTM':
        model = CNN_1D_LSTM(num_features=config['num_features'], sequence_length=config['window_size'], conv_depth=int(config['conv_depth']), filter_size=int(config['conv_units']), kernel_size=kernel_size_1d, recurrent_depth=config['rec_den_depth'], recurrent_units=int(config['rec_den_units']), dropout=config['dropout'])
    elif config['architecture'] == 'TCN':
        model = TCN(num_features=config['num_features'], num_channels=[int(config['conv_units'])]*int(config['conv_depth']), kernel_size=kernel_size_1d, dropout=config['dropout'])
       
    
    optimizer = lion_pytorch.Lion(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'], decoupled_weight_decay=True)


    if config['scheduler_name'] == 'CosineAnnealing':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['t_max'])
    elif config['scheduler_name'] == 'ReduceOnPlateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=config['factor'], patience=5)

    return criterion, model, optimizer, scheduler