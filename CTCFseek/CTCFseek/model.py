import torch
import torch.nn as nn
import torch.nn.functional as F

class MotifScan1D(nn.Module):
    """JASPAR CTCF MA0139.2 (15 bp) as a convolution on both strands -> 2 channels, divided by the
    consensus score 'top'. Fine-tuned in training; weights and 'top' are loaded from the state_dict."""
    def __init__(self, n_channels=2, motif_len=15):
        super().__init__()
        self.conv = nn.Conv1d(4, n_channels, motif_len, padding="same", bias=False)
        self.register_buffer("top", torch.ones(n_channels, 1))

    def forward(self, x):
        return self.conv(x) / self.top

class DilatedResidualBlock1D(nn.Module):
    """x + Dropout(GELU(BatchNorm(Conv1d(x, kernel k, dilation d))))."""
    def __init__(self, channels, k, dilation, dropout_rate, activation):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, k, padding=dilation * (k - 1) // 2, dilation=dilation)
        self.norm = nn.BatchNorm1d(channels)
        self.act = activation
        self.drop = nn.Dropout(dropout_rate)

    def forward(self, x):
        return x + self.drop(self.act(self.norm(self.conv(x))))

class CTCFSeek(nn.Module):
    def __init__(self,
                 input_length=5000,
                 output_length=1000,
                 bin_size=10,
                 n_filters=64,
                 first_kernel_size=25,
                 num_res_blocks=9,
                 res_kernel_size=3,
                 dropout_rate=0.1478862057089688,
                 activation=nn.GELU,
                 n_motif_channels=2,
                 motif_len=15,
                 use_atac=True,
                 use_motif=True):
        super().__init__()
        self.input_length, self.output_length, self.bin_size = input_length, output_length, bin_size
        self.use_atac, self.use_motif = use_atac, use_motif
        self.motif_bank = MotifScan1D(n_motif_channels, motif_len)
        in_ch = 4 + int(use_atac) + n_motif_channels * int(use_motif)
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, n_filters, first_kernel_size, padding="same"),
            nn.BatchNorm1d(n_filters),
            activation())
        self.blocks = nn.Sequential(*[
            DilatedResidualBlock1D(n_filters, res_kernel_size, 2 ** i, dropout_rate, activation())
            for i in range(num_res_blocks)])
        self.receptive_field = first_kernel_size + (res_kernel_size - 1) * (2 ** num_res_blocks - 1)  # 1047 bp
        self.head_cls = nn.Linear(n_filters, 1)
        self.head_sig = nn.Linear(n_filters, 1)

    def forward(self, x, atac=None):
        """x: one-hot DNA (B, 4, L), N = all zeros; atac: ATAC CPM per bp (B, L), ignored if use_atac=False.
        Returns binding logits (B, n_bins) and log1p(ChIP CPM) (B, n_bins) for the central output_length bp."""
        parts = [x]
        if self.use_atac:
            parts.append(torch.log1p(atac.float()).unsqueeze(1))               # atac_transform = log1p
        if self.use_motif:
            parts.append(self.motif_bank(x))                                   # (B, 2, L)
        h = self.blocks(self.stem(torch.cat(parts, 1)))                        # (B, 64, L)
        t = F.avg_pool1d(h, self.bin_size).transpose(1, 2)                     # (B, L/10, 64)
        k = self.output_length // self.bin_size
        c0 = (t.shape[1] - k) // 2
        t = t[:, c0:c0 + k]                                                    # central 100 bins
        return self.head_cls(t).squeeze(-1), self.head_sig(t).squeeze(-1)

