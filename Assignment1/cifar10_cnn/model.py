"""CIFAR-10 ResNet-20 with the parameter layout of Yaofo Chen's checkpoint."""

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.downsample = nn.Identity()
        if stride != 1 or in_channels != channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride, bias=False),
                nn.BatchNorm2d(channels),
            )

    def forward(self, inputs):
        features = torch.relu(self.bn1(self.conv1(inputs)))
        features = self.bn2(self.conv2(features))
        return torch.relu(features + self.downsample(inputs))


def residual_stage(in_channels, channels, stride):
    return nn.Sequential(
        ResidualBlock(in_channels, channels, stride),
        ResidualBlock(channels, channels),
        ResidualBlock(channels, channels),
    )


class CifarResNet20(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = residual_stage(16, 16, 1)
        self.layer2 = residual_stage(16, 32, 2)
        self.layer3 = residual_stage(32, 64, 2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, 10)

    def forward(self, inputs):
        features = torch.relu(self.bn1(self.conv1(inputs)))
        features = self.layer3(self.layer2(self.layer1(features)))
        return self.fc(self.avgpool(features).flatten(1))


def get_model():
    return CifarResNet20()


def get_dummy_input():
    return torch.zeros(1, 3, 32, 32)
