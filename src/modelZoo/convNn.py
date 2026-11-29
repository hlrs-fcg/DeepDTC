import torch
import torch.nn as nn
import numpy as np

class convNn(nn.Module):
    def __init__(
        self,
        input_size=(40, 40, 40),
        num_outputs=9,
        channels=(16, 32, 64),
        fc_dims=(256, 128),
        dropout=0.3,
        kernel_size=3,
        use_batchnorm=False
    ):
        super().__init__()

        self.input_size = input_size
        self.num_outputs = num_outputs

        conv_layers = []
        in_channels = 1

        for out_channels in channels:
            conv_layers.append(
                nn.Conv3d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2
                )
            )

            if use_batchnorm:
                conv_layers.append(nn.BatchNorm3d(out_channels))

            conv_layers.append(nn.ReLU())
            conv_layers.append(nn.MaxPool3d(2))

            in_channels = out_channels

        self.conv_layers = nn.Sequential(*conv_layers)

        self.flattened_size = self._calculate_flattened_size()

        fc_layers = []
        in_dim = self.flattened_size

        for dim in fc_dims:
            fc_layers.append(nn.Linear(in_dim, dim))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(dropout))
            in_dim = dim

        fc_layers.append(nn.Linear(in_dim, num_outputs))

        self.fc_layers = nn.Sequential(*fc_layers)

    def _calculate_flattened_size(self):
        dummy_input = torch.zeros(1, 1, *self.input_size)
        output = self.conv_layers(dummy_input)
        return int(np.prod(output.shape[1:]))

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        return self.fc_layers(x)
