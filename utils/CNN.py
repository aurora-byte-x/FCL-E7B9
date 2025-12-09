import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


class SimpleCNN_2layer(nn.Module):
    def __init__(self, channels=3, n1=32, n2=64):
        super(SimpleCNN_2layer, self).__init__()
        self.n1 = n1
        self.n2 = n2
        self.conv1 = nn.Conv2d(channels, n1, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(n1, n2, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(n2 * 8 * 8, 128)
        self.pool = nn.MaxPool2d(2, 2)
        self.out_dim = 128
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, self.n2 * 8 * 8)
        x = F.relu(self.fc1(x))
        x = x.view(x.size(0), -1)
        return x



class SimpleCNN_4layer(nn.Module):
    def __init__(self, channels=3):
        super(SimpleCNN_4layer, self).__init__()
        self.conv1 = nn.Conv2d(channels, 32, kernel_size=3, padding=1)  # 32x32
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)       # 32x32
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)      # 16x16 (after pool)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)     # 16x16
        self.pool = nn.MaxPool2d(2, 2)  # Only applied after conv2 and conv4
        self.fc1 = nn.Linear(256 * 8 * 8, 512)  # Adjusted for 2 pooling layers
        self.fc2 = nn.Linear(512, 128)
        self.out_dim = 128

    def forward(self, x):
        x = F.relu(self.conv1(x))                # 32x32
        x = F.relu(self.conv2(x))                # 32x32
        x = self.pool(x)                         # 16x16
        x = F.relu(self.conv3(x))                # 16x16
        x = F.relu(self.conv4(x))                # 16x16
        x = self.pool(x)                         # 8x8
        x = x.view(-1, 256 * 8 * 8)              # Flatten
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = x.view(x.size(0), -1)
        return x

def conv_sml():
    model = SimpleCNN_2layer(1,16,16)
    return model
def conv_mid():
    model = SimpleCNN_2layer(1,32,48)
    return model
def conv_big():
    model = SimpleCNN_4layer(1)
    return model