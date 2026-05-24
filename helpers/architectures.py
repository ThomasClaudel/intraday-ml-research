"""
Neural network architectures for time-series prediction in financial trading.

This module defines various deep learning models including GRU, LSTM, CNN (1D and 2D),
CNN-LSTM hybrids, and Temporal Convolutional Networks (TCN) for predicting price movements.
Each architecture supports customizable depth, units, dropout, and normalization options.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from torch.nn.utils.parametrizations import weight_norm

class GRU(nn.Module):
    def __init__(self, num_features, recurrent_units, recurrent_depth, dropout, layer_norm=False):
        super(GRU, self).__init__()
        
        self.recurrent_depth = recurrent_depth
        self.layer_norm = layer_norm
        self.gru_layers = nn.ModuleList([
            nn.GRU(input_size=num_features if i == 0 else recurrent_units,
                    hidden_size=recurrent_units,
                    num_layers=1,
                    batch_first=True)
            for i in range(recurrent_depth)
        ])
        
        if self.layer_norm:
            self.layer_norms = nn.ModuleList([nn.LayerNorm(recurrent_units) for _ in range(recurrent_depth)])
        
        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(recurrent_depth)])
        self.fc = nn.Linear(recurrent_units, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        for i in range(self.recurrent_depth):
            x, _ = self.gru_layers[i](x)
            if self.layer_norm:
                x = self.layer_norms[i](x)
            x = self.dropouts[i](x)
        
        x = x[:, -1, :]
        x = self.fc(x)
        x = self.sigmoid(x)
        return x
    
class LSTM(nn.Module):
    def __init__(self, num_features, recurrent_units, recurrent_depth, dropout, layer_norm=False):
        super(LSTM, self).__init__()
        
        self.recurrent_depth = recurrent_depth
        self.layer_norm = layer_norm
        self.lstm_layers = nn.ModuleList([
            nn.LSTM(input_size=num_features if i == 0 else recurrent_units,
                    hidden_size=recurrent_units,
                    num_layers=1,
                    batch_first=True)
            for i in range(recurrent_depth)
        ])
        
        if self.layer_norm:
            self.layer_norms = nn.ModuleList([nn.LayerNorm(recurrent_units) for _ in range(recurrent_depth)])
        
        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(recurrent_depth)])
        self.fc = nn.Linear(recurrent_units, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        for i in range(self.recurrent_depth):
            x, _ = self.lstm_layers[i](x)
            if self.layer_norm:
                x = self.layer_norms[i](x)
            x = self.dropouts[i](x)
        
        x = x[:, -1, :]
        x = self.fc(x)
        x = self.sigmoid(x)
        return x
    
    
    
class CNN_2D(nn.Module):
    def __init__(self, num_features, sequence_length, conv_depth, filter_size, kernel_size, dense_depth, dense_units, dropout, batch_norm=True):
        super(CNN_2D, self).__init__()
        
        conv_layers = []
        in_channels = 1
        for i in range(conv_depth):
            conv_layers.append(nn.Conv2d(in_channels=in_channels, out_channels=filter_size, kernel_size=kernel_size))
            if batch_norm:
                conv_layers.append(nn.BatchNorm2d(filter_size))
            conv_layers.append(nn.ReLU())
            in_channels = filter_size
        
        self.conv_layers = nn.Sequential(*conv_layers)
        self.pool = nn.MaxPool2d(kernel_size=(2, 2))
        self.flatten_size = self._calculate_flatten_size(num_features, sequence_length, kernel_size, filter_size, conv_depth)
        dense_layers = []
        in_features = self.flatten_size
        for i in range(dense_depth):
            dense_layers.append(nn.Linear(in_features=in_features, out_features=dense_units))
            dense_layers.append(nn.ReLU())
            dense_layers.append(nn.Dropout(dropout))
            in_features = dense_units
        
        dense_layers.append(nn.Linear(in_features=dense_units, out_features=1))
        
        self.dense_layers = nn.Sequential(*dense_layers)
        self.sigmoid = nn.Sigmoid()
    
    def _calculate_flatten_size(self, num_features, sequence_length, kernel_size, filter_size, conv_depth):
        conv_height = num_features - conv_depth * (kernel_size[0] - 1)
        conv_width = sequence_length - conv_depth * (kernel_size[1] - 1)
        pool_height = conv_height // 2
        pool_width = conv_width // 2
        
        return filter_size * pool_height * pool_width
    
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv_layers(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dense_layers(x)
        x = self.sigmoid(x)
        return x


class CNN_1D_LSTM(nn.Module):
    def __init__(self, num_features, sequence_length, conv_depth, filter_size, kernel_size, recurrent_depth, recurrent_units, dropout, batch_norm=True):
        super(CNN_1D_LSTM, self).__init__()

        conv_layers = []
        in_channels = num_features
        for i in range(conv_depth):
            conv_layers.append(nn.Conv1d(in_channels=in_channels, out_channels=filter_size, kernel_size=kernel_size, padding=1))
            if batch_norm:
                conv_layers.append(nn.BatchNorm1d(filter_size))
            conv_layers.append(nn.ReLU())
            in_channels = filter_size
        
        self.conv_layers = nn.Sequential(*conv_layers)
        self.maxpool = nn.MaxPool1d(kernel_size=2)
        self.lstm = nn.LSTM(input_size=filter_size, hidden_size=recurrent_units, num_layers=recurrent_depth, batch_first=True, dropout=dropout if recurrent_depth > 1 else 0)
        self.dense_out = nn.Linear(recurrent_units, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.conv_layers(x)
        x = self.maxpool(x)
        x = x.transpose(1, 2)
        self.lstm.flatten_parameters()
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        x = self.dense_out(x)
        x = self.sigmoid(x)
        
        return x

    
class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCN(nn.Module):
    def __init__(self, num_features, num_channels, kernel_size=2, dropout=0.2):
        super(TCN, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_features if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size-1) * dilation_size, dropout=dropout)]

        self.network = nn.Sequential(*layers)
        
        self.dense = nn.Linear(num_channels[-1], 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.network(x)
        x = x[:, :, -1]
        x = self.dense(x)
        return self.sigmoid(x)
    
def simple_train_test(X, y, model, batch_size=20, criterion=nn.BCELoss()):
    y_converted = y.reshape(-1, 1).astype(float)
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y_converted, dtype=torch.float32)
    dataset = TensorDataset(X_tensor, y_tensor)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    optimizer = optim.Adam(model.parameters())
    num_epochs = 10
    
    for epoch in range(num_epochs):
        model.train()  # Set the model to training mode
        running_loss = 0.0
        
        for inputs, labels in data_loader:
            optimizer.zero_grad()
            print(inputs.shape)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(data_loader)}")
    
    print("Training complete!")
    
    model.eval()
    total = 0
    correct = 0

    with torch.no_grad():
        for inputs, labels in data_loader:
            outputs = model(inputs)
            predicted = (outputs >= 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total
    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    
    
    
if __name__ == "__main__":
    
    time_window = 2
    num_features = 15
    
    recurrent_depth = 3
    recurrent_units = 32
    dense_depth = 4
    dense_units = 128
    conv_depth = 2
    conv_units = 64
    
    kernel_size_1d = 3
    kernel_size_2d = (2, 2)
    
    dropout = 0.2
    
    X = np.load(f'input_and_label_data/BTCUSD_5_X_train.npy')
    y = np.load(f'input_and_label_data/BTCUSD_5_y_train.npy')
    X, y = X[:500], y[:500]
    X = X[:, :num_features]
    X_windowed = np.array([X[i:i+time_window] for i in range(len(X) - time_window + 1)])
    y_windowed = y[(time_window-1):]
    
    
    # model = GRU(num_features=num_features, recurrent_units=recurrent_units, recurrent_depth=recurrent_depth, dropout=dropout)
    # model = LSTM(num_features=num_features, recurrent_units=recurrent_units, recurrent_depth=recurrent_depth, dropout=dropout)
    # model = CNN_1D_LSTM(num_features=num_features, sequence_length=time_window, conv_depth=conv_depth, filter_size=conv_units, kernel_size=kernel_size_1d, recurrent_depth=recurrent_depth, recurrent_units=recurrent_units, dropout=dropout)
    # model = TCN(num_features=num_features, num_channels=[conv_units]*conv_depth, kernel_size=kernel_size_1d, dropout=dropout)
    model = CNN_2D(num_features=num_features, sequence_length=time_window, conv_depth=conv_depth, filter_size=conv_units, kernel_size=kernel_size_2d, dense_depth=dense_depth , dense_units=dense_units, dropout=dropout)
    simple_train_test(X_windowed, y_windowed, model)
    