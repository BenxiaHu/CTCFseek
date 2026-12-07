import torch
import torch.nn as nn
import torch.nn.functional as F

# 5000 bp in -> 5000 bp out (500 bins of 10 bp); there is no central crop.
# Trained on K562 (ENCODE ATAC-seq + CTCF ChIP-seq, hg38) as runs/ctcf_v5_L5000.
#   context comparison on the validation chromosomes (same architecture, only L changed):
#     200 bp 0.7150 | 500 bp 0.7957 | 1 kb 0.8150 | 2 kb 0.8325 | 5 kb 0.8612 | 10 kb 0.8236
#   K562 test chromosomes chr1/8/21: auPRC 0.8490 (0.9726 inside ATAC peaks), Pearson 0.8576,
#   precision 0.812, recall 0.735; motif-only 0.3389, ATAC-only 0.1004, shuffled labels 0.0050.
# Training-only settings (recorded here; not used for prediction):
#   optimizer adam, lr 0.0028276593228640356, beta1 0.8817532613771907, beta2 0.9946664540462945,
#   weight_decay 7.28714862754634e-05, batch 51 windows, grad_clip 2.281673501871077, scheduler cosine,
#   warmup_steps 1000, binding_loss focal (gamma 0.5788591728433437), signal_loss mse,
#   lam 1.011364315289672, w_ctcf 3.350880978868211, w_atac 2.1464878877369196, atac_dropout 0.19369523998461197,
#   motif_set primary (JASPAR MA0139.2), motif_trainable True.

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
    """Fully convolutional: the predicted region is exactly the input region, one value per 10 bp.
    Bins near the window edge see zero padding instead of flanking DNA, which is what an isolated
    fragment looks like; CTCFseek_v2.py drops them when it tiles a chromosome."""
    def __init__(self,
                 input_length=5000,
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
        self.input_length = self.output_length = input_length      # output == input
        self.bin_size = bin_size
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
        L may be any multiple of bin_size (the network is fully convolutional).
        Returns binding logits (B, L/10) and log1p(ChIP CPM) (B, L/10), covering the whole input."""
        if x.shape[-1] % self.bin_size:
            raise ValueError(f"input length {x.shape[-1]} is not a multiple of {self.bin_size}")
        parts = [x]
        if self.use_atac:
            parts.append(torch.log1p(atac.float()).unsqueeze(1))               # atac_transform = log1p
        if self.use_motif:
            parts.append(self.motif_bank(x))                                   # (B, 2, L)
        h = self.blocks(self.stem(torch.cat(parts, 1)))                        # (B, 64, L)
        t = F.avg_pool1d(h, self.bin_size).transpose(1, 2)                     # (B, L/10, 64)
        return self.head_cls(t).squeeze(-1), self.head_sig(t).squeeze(-1)
