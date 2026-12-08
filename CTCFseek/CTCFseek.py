import os
import argparse
import numpy as np
import pandas as pd
import torch
from .model import CTCFSeek
from ._version import __version__

# When a chromosome or a region is covered, windows overlap and only the central INPUT_LENGTH - 2*edge bp
# of each window is kept, so every reported bin had at least `edge` bp of real flanking sequence.
# --model: /models/CTCFseek_dna_atac_motif_best_model.pt (full checkpoint) or a state_dict (.pth).
# Two options (choose one):
#   (1) --input  : BED regions (chrom, start, end[, peakid]) or a two-column BED (peakid, fasta)
#                  -> --output is a BED file with one row per region/sequence
#   (2) --chroms : all (chr1-22, chrX) | test (chr1, chr8, chr21) | a list such as chr1,chr8
#                  -> --output is a folder with pred_ctcf_cpm_10bp.bw and pred_ctcf_sites.narrowPeak
#                     (narrowPeak col 5 = probability x 1000, col 7 = highest predicted CPM in the site)
# Genomic input needs --fasta (hg38.fa); models that use ATAC also need --atac (<cell>.atac.cpm.bw from 03).

INPUT_LENGTH = 5000                                # bp per model window, as in training
BIN = 10                                           # output resolution (bp) -> 500 bins per window
EDGE_FRAC = 4                                      # default edge = INPUT_LENGTH // 4 = 1250 bp
CPM_DECIMALS = 2                                   # bigWig: predicted CPM rounded to 0.01, equal neighbours merged
MAIN_CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]    # chromosomes used in training
TEST_CHROMS = ["chr1", "chr8", "chr21"]                       # held out from K562 training and tuning
TRAINED = {"L": 5000, "arch": "cnn", "n_filters": 64, "first_k": 25, "n_blocks": 9, "conv_k": 3,
           "dilation": "double", "act": "gelu", "norm": "batch", "pool": "avg", "head": "linear",
           "atac_transform": "log1p"}              # must match the CTCFSeek defaults
THRESHOLDS = {"atac+motif": 0.6072,                # used only for a bare state_dict; a full checkpoint has its own
              "motif": 0.6723,                     # runs/ctcf_v5_L5000/control_no_atac
              "atac": 0.6935}                      # runs/ctcf_v5_L5000/control_no_motif
CODE = np.full(256, 4, np.uint8)                   # A,C,G,T (either case) -> 0..3; anything else -> 4 (N)
for _i, _b in enumerate("ACGT"):
    CODE[ord(_b)] = _i
    CODE[ord(_b.lower())] = _i
COMP = np.array([3, 2, 1, 0, 4], np.uint8)         # complement of A,C,G,T,N


def load_model(model_path, device=None):
    """
    Load a trained CTCFSeek model.
    Parameters
    ----------
    model_path : str
        /models/CTCFseek_dna_atac_motif_best_model.pt (full checkpoint from 06_train.py) or a state_dict (.pth).
    device : torch.device, optional
        Defaults to CUDA if available.
    Returns
    -------
    model : torch.nn.Module
    device : torch.device
    kind : str
        'atac+motif', 'motif' or 'atac' = which inputs besides DNA the model uses (read from the weights).
    threshold : float
        From the checkpoint (max F1 on validation chromosomes); THRESHOLDS[kind] for a bare state_dict.
    """
    device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        obj = torch.load(model_path, map_location=device, weights_only=True)
    except Exception:
        obj = torch.load(model_path, map_location=device, weights_only=False)    # own 06 checkpoint (trusted)
    length = INPUT_LENGTH
    if "state_dict" in obj:                                        # full checkpoint from 06_train.py
        state_dict, threshold = obj["state_dict"], obj.get("threshold")
        p = obj.get("params", {})
        bad = {k: p.get(k) for k, v in TRAINED.items() if k != "L" and p.get(k) != v}
        if bad:
            raise SystemExit(f"This checkpoint has other hyper-parameters than CTCFSeek: {bad}")
        length = int(p.get("L", INPUT_LENGTH))
    else:
        state_dict, threshold = obj, None
    w = state_dict["motif_bank.conv.weight"]                       # (2, 4, 15)
    m = w.shape[0]
    extra = state_dict["stem.0.weight"].shape[1] - 4               # 1 (ATAC) and/or m (motif) channels
    use_atac, use_motif = extra in (1, 1 + m), extra in (m, 1 + m)
    model = CTCFSeek(input_length=length, n_motif_channels=m, motif_len=w.shape[2],
                     use_atac=use_atac, use_motif=use_motif).to(device)
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        print(f"Error loading the model state_dict: {e}")
        raise e
    model.eval()
    kind = "atac+motif" if (use_atac and use_motif) else ("motif" if use_motif else "atac")
    source = "checkpoint" if threshold is not None else "THRESHOLDS"
    threshold = float(threshold) if threshold is not None else THRESHOLDS[kind]
    n_par = sum(q.numel() for q in model.parameters())
    print(f"Model loaded on {device}: inputs DNA + {kind}, {n_par:,} parameters, "
          f"context {model.input_length} bp -> {model.input_length // BIN} bins, "
          f"receptive field {model.receptive_field} bp, threshold {threshold:.4f} (from {source}).")
    return model, device, kind, threshold


def one_hot_encode(codes):
    """(N, L) codes A,C,G,T,N = 0..4 -> (N, 4, L) float32 one-hot; N -> all zeros (as in training)."""
    codes = np.asarray(codes)
    return np.stack([codes == k for k in range(4)], axis=1).astype(np.float32)


@torch.no_grad()
def run_windows(model, device, codes, atac=None, batch_size=64):
    """Windows of L bp -> binding probability and predicted ChIP CPM per 10-bp bin, (N, L/10) each.
    Forward and reverse-complement predictions are averaged."""
    probs, cpm = [], []
    for i in range(0, len(codes), batch_size):
        c = codes[i:i + batch_size]
        x = torch.from_numpy(one_hot_encode(c)).to(device)
        x_rc = torch.from_numpy(one_hot_encode(COMP[c][:, ::-1])).to(device)
        a = a_rc = None
        if atac is not None:
            a = torch.from_numpy(np.ascontiguousarray(atac[i:i + batch_size], dtype=np.float32)).to(device)
            a_rc = a.flip(1)
        l1, s1 = model(x, a)
        l2, s2 = model(x_rc, a_rc)
        logit, sig = (l1 + l2.flip(1)) / 2, (s1 + s2.flip(1)) / 2
        probs.append(torch.sigmoid(logit).cpu().numpy())
        cpm.append(np.expm1(np.maximum(sig.cpu().numpy(), 0)))
    return np.concatenate(probs), np.concatenate(cpm)


def call_sites(prob, threshold):
    """Runs of consecutive bins >= threshold -> list of (first bin, last bin + 1, highest bin)."""
    on = np.concatenate([[False], prob >= threshold, [False]]).astype(np.int8)
    d = np.diff(on)
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(s, e, s + int(np.argmax(prob[s:e]))) for s, e in zip(starts, ends)]


def resolve_edge(model, edge):
    """bp dropped at each side of a tiled window; default a quarter of the context, in whole bins."""
    e = (model.input_length // EDGE_FRAC) if edge is None else int(edge)
    e = (e // BIN) * BIN
    if model.input_length - 2 * e < BIN:
        raise SystemExit(f"--edge {e} leaves no bins in a window of {model.input_length} bp")
    return e


def open_inputs(model, fasta_path, atac_path):
    """Open hg38 FASTA and, for models that use ATAC, the ATAC CPM bigWig of the target cell."""
    import pyfaidx
    if not fasta_path:
        raise SystemExit("Genomic input needs --fasta (the hg38.fa used in training).")
    fasta = pyfaidx.Fasta(fasta_path, as_raw=True)
    bw = None
    if model.use_atac:
        if not atac_path:
            raise SystemExit("This model uses ATAC: give --atac <cell>.atac.cpm.bw.")
        import pyBigWig
        bw = pyBigWig.open(atac_path)
    return fasta, bw


# ----------------------------------------------------------------------------- option 1: regions / sequences
def fetch_window(fasta, bw, chrom, b, edge, L):
    """DNA codes and ATAC CPM for the window whose kept region of L - 2*edge bp starts at b
    (N / 0 beyond the chromosome ends)."""
    n = len(fasta[chrom])
    ws = b - edge
    lo, hi = max(ws, 0), min(ws + L, n)
    codes = np.full(L, 4, np.uint8)
    atac = np.zeros(L, np.float32)
    if hi > lo:
        codes[lo - ws:hi - ws] = CODE[np.frombuffer(fasta[chrom][lo:hi].encode("ascii"), np.uint8)]
        if bw is not None:
            atac[lo - ws:hi - ws] = np.nan_to_num(np.asarray(bw.values(chrom, lo, hi, numpy=True), np.float32))
    return codes, atac


def predict_regions(model, device, df, fasta_path, atac_path, threshold, edge, batch_size=64, chunk=2000):
    """BED regions -> one row per region. Real genomic flanks are used as context, and every scored bin
    has at least `edge` bp of them."""
    fasta, bw = open_inputs(model, fasta_path, atac_path)
    L = model.input_length
    S = L - 2 * edge                                                   # bp kept per window
    b0, k = edge // BIN, S // BIN
    rows = []
    for c0 in range(0, len(df), chunk):
        part = df.iloc[c0:c0 + chunk]
        codes, atac, spans = [], [], []
        for r in part.itertuples(index=False):
            first = (int(r.start) // BIN) * BIN                        # same 10-bp grid as training
            blocks = list(range(first, int(r.end), S))
            spans.append((len(codes), len(blocks), first))
            for b in blocks:
                cc, aa = fetch_window(fasta, bw, str(r.chrom), b, edge, L)
                codes.append(cc)
                atac.append(aa)
        prob, cpm = run_windows(model, device, np.stack(codes),
                                np.stack(atac) if bw is not None else None, batch_size)
        for r, (i0, nblk, first) in zip(part.itertuples(index=False), spans):
            p = prob[i0:i0 + nblk, b0:b0 + k].reshape(-1)
            c = cpm[i0:i0 + nblk, b0:b0 + k].reshape(-1)
            pos = first + BIN * np.arange(len(p))
            keep = (pos + BIN > int(r.start)) & (pos < int(r.end))
            p, c, pos = p[keep], c[keep], pos[keep]
            sites = call_sites(p, threshold)
            rows.append({"chrom": r.chrom, "start": int(r.start), "end": int(r.end), "peakid": r.peakid,
                         "probability": float(p.max()), "prediction": int(p.max() >= threshold),
                         "n_sites": len(sites),
                         "site_positions": ",".join(str(int(pos[j]) + BIN // 2) for _, _, j in sites),
                         "max_pred_cpm": float(c.max())})
    if bw is not None:
        bw.close()
    return pd.DataFrame(rows)


def predict_sequences(model, device, df, threshold, batch_size=64):
    """Two-column BED (peakid, fasta) -> one row per sequence. Each sequence is scored at its own length
    (padded with N to a whole number of bins), which is exactly what the network computes for that
    sequence embedded in N: the padding of a convolution and an N base are the same all-zero column.
    The sequence therefore has no genomic context, as an isolated fragment does."""
    if model.use_atac:
        raise SystemExit("This model needs ATAC: use BED input with --fasta/--atac, "
                         "or the DNA + motif model /models/CTCFseek_dna_atac_motif_best_model.pt.")
    seqs = [CODE[np.frombuffer(s.encode("ascii", errors="replace"), np.uint8)] for s in df["fasta"]]
    nbin = [max(-(-len(s) // BIN), 1) for s in seqs]
    order = np.argsort(nbin)                                           # group similar lengths into batches
    prob = [None] * len(seqs)
    cpm = [None] * len(seqs)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        width = max(nbin[j] for j in idx) * BIN
        block = np.full((len(idx), width), 4, np.uint8)
        for r, j in enumerate(idx):
            block[r, :len(seqs[j])] = seqs[j]
        p, c = run_windows(model, device, block, None, batch_size)
        for r, j in enumerate(idx):
            prob[j], cpm[j] = p[r, :nbin[j]], c[r, :nbin[j]]
    rows = []
    for (pid, seq), p, c in zip(df[["peakid", "fasta"]].itertuples(index=False), prob, cpm):
        sites = call_sites(p, threshold)
        rows.append({"peakid": pid, "fasta": seq,
                     "probability": float(p.max()), "prediction": int(p.max() >= threshold),
                     "n_sites": len(sites),
                     "site_positions": ",".join(str(j * BIN + BIN // 2) for _, _, j in sites),
                     "max_pred_cpm": float(c.max())})
    return pd.DataFrame(rows)


def predict(model_path, input_path, output_path, fasta=None, atac=None, threshold=None, edge=None,
            batch_size=64):
    """
    Option 1. BED input (chrom, start, end[, peakid]) or two-column BED (peakid, fasta) -> BED.
    """
    df = pd.read_csv(input_path, sep='\t', header=None, comment='#')
    model, device, kind, thr = load_model(model_path)
    threshold = thr if threshold is None else float(threshold)
    print(f"Threshold used: {threshold:.4f}")
    if df.shape[1] == 2:
        df.columns = ['peakid', 'fasta']
        df['fasta'] = df['fasta'].astype(str).str.upper()
        if (df['fasta'].str.len() == 0).any():
            raise SystemExit("Empty sequence in the input.")
        out = predict_sequences(model, device, df, threshold, batch_size)
    elif df.shape[1] >= 3:
        df = df.iloc[:, :4].copy()
        df.columns = ['chrom', 'start', 'end', 'peakid'][:df.shape[1]]
        if 'peakid' not in df:
            df['peakid'] = df['chrom'] + ':' + df['start'].astype(str) + '-' + df['end'].astype(str)
        if (df['end'] <= df['start']).any():
            raise SystemExit("BED rows with end <= start.")
        e = resolve_edge(model, edge)
        print(f"dropping {e} bp at each side of every window (step {model.input_length - 2 * e} bp)")
        out = predict_regions(model, device, df, fasta, atac, threshold, e, batch_size)
    else:
        raise SystemExit("Input must be BED (chrom, start, end, peakid) or a two-column BED (peakid, fasta).")
    out.to_csv(output_path, sep='\t', index=False)
    print(f"Wrote predictions to {os.path.abspath(output_path)}")


# ----------------------------------------------------------------------------- option 2: whole chromosomes
def predict_chromosome(model, device, fasta, bw, chrom, edge, batch_size=64):
    """Whole chromosome -> probability and predicted ChIP CPM per 10-bp bin (bin i = i*10 .. i*10+10).
    Windows of L bp overlap by 2*edge; tile t contributes the bins of [t*S, t*S+S), S = L - 2*edge."""
    L = model.input_length
    S = L - 2 * edge
    n = len(fasta[chrom])
    nk = -(-n // S)
    seq = np.full(nk * S + 2 * L, 4, np.uint8)                         # L bp of N padding on each side
    seq[L:L + n] = CODE[np.frombuffer(fasta[chrom][0:n].encode("ascii"), np.uint8)]
    win = np.lib.stride_tricks.sliding_window_view(seq, L)[L - edge::S][:nk]
    atac_win = None
    if bw is not None:
        atac = np.zeros(len(seq), np.float32)
        atac[L:L + n] = np.nan_to_num(np.asarray(bw.values(chrom, 0, n, numpy=True), np.float32))
        atac_win = np.lib.stride_tricks.sliding_window_view(atac, L)[L - edge::S][:nk]
    prob, cpm = run_windows(model, device, win, atac_win, batch_size)
    b0, k = edge // BIN, S // BIN
    nb = -(-n // BIN)
    return prob[:, b0:b0 + k].reshape(-1)[:nb], cpm[:, b0:b0 + k].reshape(-1)[:nb]


def add_bigwig(bw, chrom, n, vals, chunk=1_000_000):
    """Write one chromosome compactly, as bamCoverage does: values rounded to CPM_DECIMALS, neighbouring
    bins with the same value merged into one interval, zero intervals not written."""
    v = np.round(vals.astype(np.float64), CPM_DECIMALS)
    cut = np.flatnonzero(np.diff(v) != 0) + 1                         # bins where the value changes
    starts = np.concatenate([[0], cut])
    ends = np.concatenate([cut, [len(v)]])
    keep = v[starts] != 0
    starts, ends = starts[keep], ends[keep]
    s_bp = (starts * BIN).tolist()
    e_bp = np.minimum(ends * BIN, n).tolist()
    vals_out = v[starts].tolist()
    for i in range(0, len(s_bp), chunk):
        j = min(i + chunk, len(s_bp))
        bw.addEntries([chrom] * (j - i), s_bp[i:j], ends=e_bp[i:j], values=vals_out[i:j])


def predict_genome(model_path, chroms, output_dir, fasta_path, atac_path, threshold=None, edge=None,
                   batch_size=64):
    """
    Option 2. Whole chromosomes -> bigWig of predicted ChIP CPM + predicted sites (narrowPeak).
    """
    import pyBigWig
    model, device, kind, thr = load_model(model_path)
    threshold = thr if threshold is None else float(threshold)
    e = resolve_edge(model, edge)
    print(f"Threshold used: {threshold:.4f}; dropping {e} bp at each side of every window "
          f"(step {model.input_length - 2 * e} bp)")
    fasta, bw = open_inputs(model, fasta_path, atac_path)
    chroms = MAIN_CHROMS if chroms == "all" else TEST_CHROMS if chroms == "test" else chroms.split(",")
    bad = [c for c in chroms if c not in fasta.keys() or (bw is not None and bw.chroms(c) != len(fasta[c]))]
    if bad:
        raise SystemExit(f"Missing from the FASTA, or a different length in the ATAC bigWig: {bad}")
    os.makedirs(output_dir, exist_ok=True)
    sizes = [(c, len(fasta[c])) for c in chroms]
    out_c = pyBigWig.open(os.path.join(output_dir, "pred_ctcf_cpm_10bp.bw"), "w")
    out_c.addHeader(sizes)
    with open(os.path.join(output_dir, "pred_ctcf_sites.narrowPeak"), "w") as bed:
        for c, n in sizes:
            p, cpm = predict_chromosome(model, device, fasta, bw, c, e, batch_size)
            add_bigwig(out_c, c, n, cpm)
            sites = call_sites(p, threshold)
            for k, (s, en, j) in enumerate(sites, 1):
                start, end = s * BIN, min(en * BIN, n)
                bed.write(f"{c}\t{start}\t{end}\t{c}_site{k}\t{int(round(1000 * p[j]))}\t.\t{cpm[s:en].max():.3f}"
                          f"\t-1\t-1\t{j * BIN + BIN // 2 - start}\n")   # col 5 = probability x 1000, col 7 = CPM
            print(f"{c}: {len(sites)} predicted sites", flush=True)
    out_c.close()
    if bw is not None:
        bw.close()
    print(f"Wrote predictions to {os.path.abspath(output_dir)}")


def main():
    parser = argparse.ArgumentParser(
        description='CTCF binding predictor: predict CTCF binding from DNA (+ ATAC-seq) with a trained CTCFSeek model.')
    parser.add_argument('--model', type=str, required=True,
                        help='best_model.pt (full checkpoint) or a state_dict (.pth).')
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument('--input', type=str,
                       help='Option 1: BED (chrom, start, end, peakid) or two-column BED (peakid, fasta).')
    where.add_argument('--chroms', type=str,
                       help='Option 2: all (chr1-22, chrX), test (chr1, chr8, chr21) or a list such as chr1,chr8.')
    parser.add_argument('--output', type=str, required=True,
                        help='Option 1: output BED file. Option 2: output folder.')
    parser.add_argument('--fasta', type=str, default=None, help='hg38 FASTA (needed for genomic input).')
    parser.add_argument('--atac', type=str, default=None,
                        help='ATAC CPM bigWig of the target cell (bigwig/<cell>.atac.cpm.bw).')
    parser.add_argument('--threshold', type=float, default=None, help='Override the threshold stored in the model.')
    parser.add_argument('--edge', type=int, default=None,
                        help='bp discarded at each side of every tiled window (default: a quarter of the '
                             'context, 1250 bp). Every reported bin then has at least this much real flank.')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument("-V", "--version", action="version", version="%(prog)s {}".format(__version__),
                        help="Print version and exit")
    args = parser.parse_args()
    if args.input:
        predict(args.model, args.input, args.output, args.fasta, args.atac, args.threshold, args.edge,
                args.batch_size)
    else:
        predict_genome(args.model, args.chroms, args.output, args.fasta, args.atac, args.threshold, args.edge,
                       args.batch_size)
    print(f"Model path: {os.path.abspath(args.model)}")
    print(f"Input: {os.path.abspath(args.input) if args.input else 'chromosomes ' + args.chroms}")
    print(f"Output path: {os.path.abspath(args.output)}")


if __name__ == '__main__':
    main()
