"""Exercise 2: fully connected networks on 40x60 (height x width) grayscale spots."""
import torch.nn as nn

from .base import ParkingModel

IN_FEATURES = 40 * 60


def _kaiming_init(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class SmallFullyConnectedNet(ParkingModel):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(IN_FEATURES, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )
        _kaiming_init(self)

    def forward(self, x):
        return self.model(x.flatten(1))


class MediumFullyConnectedNet(ParkingModel):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(IN_FEATURES, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout * 0.9),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        _kaiming_init(self)

    def forward(self, x):
        return self.model(x.flatten(1))


class BigFullyConnectedNet(ParkingModel):
    def __init__(self, dropout=0.4):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(IN_FEATURES, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout * 0.75),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        _kaiming_init(self)

    def forward(self, x):
        return self.model(x.flatten(1))
