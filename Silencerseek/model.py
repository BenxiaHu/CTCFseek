import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
class ResidualBlock1D(nn.Module):
    def __init__(self, in_c, out_c, k, stride=1, padding=0):
        super().__init__()
        self.conv1 = nn.Conv1d(in_c, out_c, k, stride, padding, bias=False)
        self.bn1   = nn.BatchNorm1d(out_c)
        self.relu  = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_c, out_c, k, 1, padding, bias=False)
        self.bn2   = nn.BatchNorm1d(out_c)
        if in_c!=out_c or stride!=1:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm1d(out_c)
            )
        else:
            self.downsample = None

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample:
            identity = self.downsample(x)
        if out.shape[2]!=identity.shape[2]:
            diff = identity.shape[2] - out.shape[2]
            out = F.pad(out, (diff//2, diff-diff//2))
        out += identity
        return self.relu(out)


class SilencerSeek(nn.Module):
    def __init__(self,
                 conv_out_channels=256,
                 conv_kernel_size=4,
                 dropout_rate=0.2207430260665108,
                 initial_dropout_rate=0.42364480040388386,
                 residual_dropout_rate=0.2603762198438144,
                 fc1_out_features=256,
                 num_res_blocks=3,
                 fc_layers=2,
                 activation=nn.ReLU(inplace=True),
                 sequence_length=200):
        super().__init__()
        layers = [
            nn.Conv1d(5, conv_out_channels, conv_kernel_size,
                      padding=conv_kernel_size//2, bias=False),
            nn.BatchNorm1d(conv_out_channels, momentum=0.1),
            activation,
            nn.MaxPool1d(2,2),
            nn.Dropout(initial_dropout_rate)
        ]
        for _ in range(num_res_blocks):
            layers += [
                ResidualBlock1D(conv_out_channels, conv_out_channels,
                                conv_kernel_size,
                                padding=conv_kernel_size//2),
                nn.Dropout(residual_dropout_rate)
            ]
        self.conv_net = nn.Sequential(*layers)

        # with torch.no_grad():
        #     dummy = self.conv_net(torch.zeros(1,5,sequence_length))
        #     self.flatten_dim = int(np.prod(dummy.shape[1:]))

        fc = []
        in_dim = 25600 #self.flatten_dim
        for _ in range(fc_layers-1):
            fc += [nn.Linear(in_dim, fc1_out_features), activation, nn.Dropout(dropout_rate)]
            in_dim = fc1_out_features
        fc.append(nn.Linear(in_dim,1))
        self.fc = nn.Sequential(*fc)

    def forward(self, x):
        x = self.conv_net(x)
        x = x.view(x.size(0), -1)
        return self.fc(x).squeeze(1)