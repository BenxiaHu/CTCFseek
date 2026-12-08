#!/usr/bin/env python
""" — predicted effect of single variants on CTCF binding with the CTCFSeek model.

For each variant the reference and the alternative window (variant at the centre of the model's 5,000-bp
context) are predicted and compared in two ways:
  * site level, over +/- --window bp (default 100) around the variant:
      prob_ref / prob_alt = highest binding probability in the window, delta_prob = prob_alt - prob_ref,
      cpm_ref / cpm_alt   = highest predicted ChIP CPM,                log2fc_cpm = log2((cpm_alt+1)/(cpm_ref+1)).
    A stronger neighbouring site that the variant does not touch can hide a real effect here (both maxima fall on it).
  * bin level, over everything the variant can reach (+/- reach bp, 530 for the DNA + motif model: half of the
    receptive field plus half of the motif scanner; bins further away are identical in ref and alt):
      alt - ref bin by bin; delta_prob_bin_max / delta_cpm_bin_max = the difference of the bin with the largest
      |difference|, sign kept (negative = binding lost). offset_prob_bin_max = where that bin lies, in bp from the variant.
A set of random SNVs (--null) is scored alongside as a null distribution, and every variant gets the empirical
percentile of its |delta| among them (null_percentile for delta_prob, null_percentile_bin_max for
delta_prob_bin_max). Without it an effect size means nothing. With --null-bed the null SNVs are drawn inside
those regions (e.g. known CTCF peaks) instead of anywhere in the genome: the right comparison for variants that
lie in sites, because a SNV in the middle of nowhere changes nothing and almost any variant in a site beats it.

Input (--input): headerless BED  chrom  pos(1-based)  ref  alt  [id]
  from a VCF:  awk 'BEGIN{OFS="\\t"} !/^#/ {print $1,$2,$4,$5,$3}' in.vcf > variants.bed
  (split multi-allelic rows first, e.g. bcftools norm -m -any)
Model: /models/CTCFseek_dna_motif_best_model.pt (DNA + motif, no ATAC needed) = the sequence effect alone.
With --atac and the atac+motif model the same accessibility track is used for both alleles (SNVs only); because
CTCF binding itself shapes accessibility, that biases the effect sizes towards 0. Run both and compare.
Indels are scored too (variant_type = indel), but the right flank of the alt window is shifted by
len(alt) - len(ref) bp, so the bin-level columns are only clean for SNVs; the null is SNVs."""
import argparse
import os

import numpy as np
import pandas as pd
import pyfaidx
import torch
from CTCFseek.CTCFseek import BIN, CODE, load_model, one_hot_encode, run_windows
from CTCFseek._version import __version__

MOTIF_HALF = 30                                    # bp around the variant in which the motif scanner is read
STATS = {"delta_prob": "null_percentile", "delta_prob_bin_max": "null_percentile_bin_max"}
ATAC_NOTE = ("note: the ATAC/DNase track is held fixed between the two alleles. CTCF binding itself shapes "
             "accessibility, so a variant that really abolishes binding would also lower the signal; the effect sizes "
             "here are therefore biased towards 0. Compare with the DNA + motif model (no --atac).")


def reach_bp(model):
    """bp on each side of a base that can still change a bin: half the receptive field, plus half of the
    motif scanner (it is applied to the DNA before the first convolution) when the model uses it."""
    half = (model.receptive_field - 1) // 2
    if model.use_motif:
        half += (model.motif_bank.conv.kernel_size[0] - 1) // 2
    return half


def affected_bins(first, last, reach, n_bins):
    """Bins [lo, hi) whose prediction can depend on the window positions first..last.
    Bin i reads positions 10*i - reach .. 10*i + 9 + reach."""
    lo = max(-(-(first - (BIN - 1) - reach) // BIN), 0)                    # ceil((first - 9 - reach) / 10)
    hi = min((last + reach) // BIN + 1, n_bins)
    return lo, hi


def norm_chrom(c, contigs):
    """1 -> chr1, MT -> chrM, whichever spelling the FASTA uses."""
    for cand in (c, "chr" + c, "chrM" if c in ("MT", "chrMT") else c):
        if cand in contigs:
            return cand
    return c


def fetch(fa, chrom, start, end):
    """Codes for [start, end); positions outside the chromosome become N (4)."""
    n = len(fa[chrom])
    lo, hi = max(start, 0), min(end, n)
    out = np.full(end - start, 4, np.uint8)
    if hi > lo:
        out[lo - start:hi - start] = CODE[np.frombuffer(fa[chrom][lo:hi].encode("ascii"), np.uint8)]
    return out


def fetch_atac(bw, chrom, start, end):
    """ATAC/DNase CPM for [start, end); 0 outside the chromosome."""
    n = bw.chroms(chrom)
    out = np.zeros(end - start, np.float32)
    lo, hi = max(start, 0), min(end, n)
    if hi > lo:
        out[lo - start:hi - start] = np.nan_to_num(np.asarray(bw.values(chrom, lo, hi, numpy=True), np.float32))
    return out


def open_atac(path, fa, chroms):
    """Open the ATAC/DNase bigWig and check that it covers the chromosomes in use, with the FASTA's lengths."""
    import pyBigWig
    bw = pyBigWig.open(path)
    sizes = bw.chroms()
    bad = sorted(c for c in chroms if sizes.get(c) != len(fa[c]))
    if bad:
        raise SystemExit(f"Missing from the ATAC bigWig, or a different length than in the FASTA: {bad[:10]}")
    return bw


def allele_windows(fa, chrom, pos0, ref, alt, L):
    """Reference and alternative L-bp windows with the variant's first base at index L // 2."""
    half = L // 2
    ref_win = fetch(fa, chrom, pos0 - half, pos0 - half + L)
    alt_codes = CODE[np.frombuffer(alt.encode("ascii"), np.uint8)]
    right = fetch(fa, chrom, pos0 + len(ref), pos0 + len(ref) + L)
    alt_win = np.concatenate([ref_win[:half], alt_codes, right])[:L]
    return ref_win, alt_win


@torch.no_grad()
def motif_best(model, device, wins, lo, hi, batch_size=64):
    """Best CTCF motif score of the model's scanner in window positions [lo, hi)."""
    if not model.use_motif:
        return np.full(len(wins), np.nan)
    out = []
    for i in range(0, len(wins), batch_size):
        x = torch.from_numpy(one_hot_encode(wins[i:i + batch_size])).to(device)
        out.append(model.motif_bank(x)[:, :, lo:hi].amax(2).amax(1).cpu().numpy())
    return np.concatenate(out)


def read_variants(path, contigs):
    """Headerless BED chrom pos ref alt [id] -> DataFrame (chrom, pos, ref, alt, id, set='variant')."""
    df = pd.read_csv(path, sep="\t", header=None, comment="#", dtype=str, keep_default_na=False)
    if df.shape[1] < 4:
        raise SystemExit("Input must be a headerless BED with the columns chrom pos ref alt [id].")
    df = df.iloc[:, :5].copy()
    df.columns = ["chrom", "pos", "ref", "alt", "id"][:df.shape[1]]
    df["chrom"] = [norm_chrom(c, contigs) for c in df["chrom"]]
    bad = sorted({c for c in df["chrom"] if c not in contigs})
    if bad:
        raise SystemExit(f"not in the FASTA: {bad[:10]}")
    pos = pd.to_numeric(df["pos"], errors="coerce")
    if pos.isna().any():
        raise SystemExit(f"pos is not a number in row(s) {list(df.index[pos.isna()][:5] + 1)}")
    df["pos"] = pos.astype(int)
    df["ref"] = df["ref"].str.upper()
    df["alt"] = df["alt"].str.upper()
    if df["alt"].str.contains(",").any():
        raise SystemExit("multi-allelic rows: split them first (bcftools norm -m -any)")
    if "id" not in df:
        df["id"] = df["chrom"] + ":" + df["pos"].astype(str) + "_" + df["ref"] + "/" + df["alt"]
    df["set"] = "variant"
    return df


def read_regions(path, contigs):
    """BED / narrowPeak -> DataFrame (chrom, start, end) restricted to the chromosomes of the FASTA."""
    bed = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2], comment="#", dtype={0: str})
    bed.columns = ["chrom", "start", "end"]
    bed["chrom"] = [norm_chrom(c, contigs) for c in bed["chrom"]]
    return bed[bed["chrom"].isin(contigs)].reset_index(drop=True)


def random_variants(fa, chroms, n, L, rng, regions=None):
    """n random SNVs: uniform over `chroms`, or inside `regions` (DataFrame chrom/start/end) when given."""
    if regions is None:
        sizes = np.array([len(fa[c]) for c in chroms], float)
    else:
        reg = regions[regions["chrom"].isin(chroms)]
        lo = np.maximum(reg["start"].to_numpy(), L)
        hi = np.array([min(e, len(fa[c]) - L) for c, e in zip(reg["chrom"], reg["end"])])
        use = hi > lo
        reg_chrom, lo, hi = reg["chrom"].to_numpy()[use], lo[use], hi[use]
        if not len(reg_chrom):
            raise SystemExit("--null-bed: no region on the chromosomes of the input variants")
        weight = (hi - lo).astype(float)
    rows = []
    while len(rows) < n:
        if regions is None:
            c = chroms[int(rng.choice(len(chroms), p=sizes / sizes.sum()))]
            p = int(rng.integers(L, len(fa[c]) - L))
        else:
            k = int(rng.choice(len(reg_chrom), p=weight / weight.sum()))
            c, p = str(reg_chrom[k]), int(rng.integers(lo[k], hi[k]))
        b = fa[c][p:p + 1].upper()
        if b not in ("A", "C", "G", "T"):
            continue
        alt = str(rng.choice([x for x in "ACGT" if x != b]))
        rows.append((c, p + 1, b, alt, f"null_{len(rows) + 1}", "null"))
    return pd.DataFrame(rows, columns=["chrom", "pos", "ref", "alt", "id", "set"])


def check_alleles(fa, df):
    """Add genome_ref, ref_matches_genome, status (ok / ref_mismatch / bad_allele) and variant_type."""
    genome_ref, status = [], []
    for r in df.itertuples(index=False):
        pos0 = int(r.pos) - 1
        g = fa[r.chrom][pos0:pos0 + len(r.ref)].upper()
        genome_ref.append(g)
        if not r.ref or not r.alt or set(r.ref + r.alt) - set("ACGT"):
            status.append("bad_allele")                                    # symbolic, *, N, empty
        elif g != r.ref:
            status.append("ref_mismatch")
        else:
            status.append("ok")
    df = df.copy()
    df["genome_ref"] = genome_ref
    df["ref_matches_genome"] = [int(g == r) for g, r in zip(genome_ref, df["ref"])]
    df["status"] = status
    df["variant_type"] = np.where((df["ref"].str.len() == 1) & (df["alt"].str.len() == 1), "SNV", "indel")
    return df


def effect_columns(prob_ref, prob_alt, cpm_ref, cpm_alt, cbin, k, aff, centre, thr):
    """Site-level (+/- k bins around the centre bin) and bin-level (bins aff = [a0, a1)) effect of one variant."""
    lo, hi = max(cbin - k, 0), min(cbin + k + 1, len(prob_ref))
    pr, pa, cr, ca = prob_ref[lo:hi], prob_alt[lo:hi], cpm_ref[lo:hi], cpm_alt[lo:hi]
    a0, a1 = aff
    dp = prob_alt[a0:a1] - prob_ref[a0:a1]
    dc = cpm_alt[a0:a1] - cpm_ref[a0:a1]
    jp, jc = int(np.argmax(np.abs(dp))), int(np.argmax(np.abs(dc)))
    return {"prob_ref": float(pr.max()), "prob_alt": float(pa.max()),
            "delta_prob": float(pa.max() - pr.max()),
            "delta_prob_bin_max": float(dp[jp]),
            "offset_prob_bin_max": int(BIN * (a0 + jp) + BIN // 2 - centre),
            "prob_ref_centre": float(prob_ref[cbin]), "prob_alt_centre": float(prob_alt[cbin]),
            "cpm_ref": float(cr.max()), "cpm_alt": float(ca.max()),
            "log2fc_cpm": float(np.log2((ca.max() + 1) / (cr.max() + 1))),
            "delta_cpm_bin_max": float(dc[jc]),
            "bound_ref": int(pr.max() >= thr), "bound_alt": int(pa.max() >= thr)}


def score_rows(model, device, fa, bw, df, window, reach, thr, batch_size):
    """Score every row of df (variants and null SNVs): ref and alt window, then the effect columns."""
    L = model.input_length
    nb = L // BIN
    centre = L // 2                                                        # window index of the variant
    cbin = centre // BIN
    k = window // BIN
    mlo, mhi = centre - MOTIF_HALF, centre + MOTIF_HALF
    rows = []
    for s in range(0, len(df), batch_size):
        part = df.iloc[s:s + batch_size]
        wins, atacs = [], []
        for r in part[part["status"] == "ok"].itertuples(index=False):
            pos0 = int(r.pos) - 1
            rw, aw = allele_windows(fa, r.chrom, pos0, r.ref, r.alt, L)
            wins += [rw, aw]
            if bw is not None:
                v = fetch_atac(bw, r.chrom, pos0 - centre, pos0 - centre + L)
                atacs += [v, v]                                            # the same track for both alleles
        if wins:
            w = np.stack(wins)
            prob, cpm = run_windows(model, device, w, np.stack(atacs) if bw is not None else None, batch_size)
            mot = motif_best(model, device, w, mlo, mhi, batch_size)
        i = 0
        for r in part.itertuples(index=False):
            row = {"chrom": r.chrom, "pos": int(r.pos), "ref": r.ref, "alt": r.alt, "id": r.id, "set": r.set,
                   "variant_type": r.variant_type, "ref_matches_genome": int(r.ref_matches_genome),
                   "genome_ref": r.genome_ref, "status": r.status}
            if r.status == "ok":
                aff = affected_bins(centre, centre + max(len(r.ref), len(r.alt)) - 1, reach, nb)
                row.update(effect_columns(prob[i], prob[i + 1], cpm[i], cpm[i + 1], cbin, k, aff, centre, thr))
                row.update(motif_ref=float(mot[i]), motif_alt=float(mot[i + 1]),
                           delta_motif=float(mot[i + 1] - mot[i]))
                i += 2
            rows.append(row)
        print(f"  {min(s + batch_size, len(df))}/{len(df)}", end="\r", flush=True)
    print()
    return pd.DataFrame(rows)


def add_percentiles(out):
    """Empirical percentile of |delta| among the null SNVs, for the site-level and the bin-level statistic."""
    null = out[(out["set"] == "null") & (out["status"] == "ok")]
    real = (out["set"] == "variant") & (out["status"] == "ok")
    for stat, col in STATS.items():
        out[col] = np.nan
        if len(null):
            nd = np.sort(np.abs(null[stat].to_numpy()))
            out.loc[real, col] = 100 * np.searchsorted(nd, np.abs(out.loc[real, stat].to_numpy())) / len(nd)
    return out


def report(out, output_path):
    """Print what was scored, the null cut-offs, and the 20 largest effects."""
    real = out[out["set"] == "variant"]
    ok = real[real["status"] == "ok"]
    for st, text in (("ref_mismatch", "REF does not match hg38 (check the build and the strand)"),
                     ("bad_allele", "alleles that are not plain A/C/G/T")):
        n = int((real["status"] == st).sum())
        if n:
            print(f"\n{n} variants with {text}: not scored")
    null = out[(out["set"] == "null") & (out["status"] == "ok")]
    for stat in STATS:
        if len(null):
            a = np.abs(null[stat])
            cut = np.quantile(a, 0.99)
            print(f"\n{stat}: null |delta| median {np.median(a):.4f}, 99th pct {cut:.4f}; "
                  f"{int((np.abs(ok[stat]) > cut).sum())} of {len(ok)} variants above it")
    cols = ["id", "chrom", "pos", "ref", "alt", "prob_ref", "prob_alt", "delta_prob", "delta_prob_bin_max",
            "delta_cpm_bin_max", "delta_motif", "bound_ref", "null_percentile_bin_max"]
    print("\nlargest |delta_prob_bin_max|:")
    print(ok[[c for c in cols if c in ok.columns]].head(20).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n-> {os.path.abspath(output_path)}")


def score_variants(model_path, input_path, fasta_path, output_path, atac_path=None, window=100, n_null=2000,
                   null_bed=None, batch_size=64, seed=0):
    """
    Predict the effect of every variant in a bed (chrom, pos, ref, alt[, id]) on CTCF binding, next to
    n_null random SNVs as the null distribution; write one row per variant (and null SNV) to a BED file.
    """
    model, device, kind, thr = load_model(model_path)
    if model.use_atac and not atac_path:
        raise SystemExit("This model needs ATAC: give --atac, or use the DNA + motif model "
                         "/models/CTCFseek_dna_motif_best_model.pt for sequence-only scoring.")
    if atac_path and not model.use_atac:
        print("note: this model does not use ATAC; --atac is ignored")
        atac_path = None
    L = model.input_length
    reach = reach_bp(model)
    fa = pyfaidx.Fasta(fasta_path, as_raw=True)
    contigs = set(fa.keys())
    df = read_variants(input_path, contigs)
    rng = np.random.default_rng(seed)
    if n_null:
        regions = read_regions(null_bed, contigs) if null_bed else None
        df = pd.concat([df, random_variants(fa, sorted(set(df["chrom"])), n_null, L, rng, regions)],
                       ignore_index=True)
    df = check_alleles(fa, df)
    bw = None
    if atac_path:
        if (df["variant_type"] == "indel").any():
            raise SystemExit("--atac supports SNVs only (the same track is used for both alleles)")
        bw = open_atac(atac_path, fa, set(df["chrom"]))
        print(ATAC_NOTE)
    print(f"{int((df['set'] == 'variant').sum())} variants + {n_null} null SNVs; site level +/-{window} bp, "
          f"bin level +/-{reach} bp around the variant")
    out = score_rows(model, device, fa, bw, df, window, reach, thr, batch_size)
    if bw is not None:
        bw.close()
    if not (out["status"] == "ok").any():
        raise SystemExit("no variant could be scored: check the REF alleles, the build and the allele format")
    out = add_percentiles(out)
    out = out.sort_values("delta_prob_bin_max", key=lambda s: -s.abs())
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    out.to_csv(output_path, sep="\t", index=False)
    report(out, output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True,
                        help="/models/CTCFseek_dna_motif_best_model.pt (sequence only) or the atac+motif model")
    parser.add_argument("--input", required=True, help="headerless BED: chrom pos ref alt [id]")
    parser.add_argument("--fasta", required=True, help="hg38 FASTA (the one used in training)")
    parser.add_argument("--output", required=True, help="output BED")
    parser.add_argument("--atac", default=None, help="ATAC/DNase CPM bigWig, for the atac+motif model (SNVs only)")
    parser.add_argument("--window", type=int, default=100,
                        help="+/- bp around the variant for the site-level columns (prob_*, delta_prob, cpm_*); "
                             "the bin-level columns always cover the whole reach")
    parser.add_argument("--null", type=int, default=2000, help="random SNVs scored as the null (0 = none)")
    parser.add_argument("--null-bed", default=None,
                        help="draw the null SNVs inside these regions (e.g. CTCF peaks) instead of genome-wide")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("-V", "--version", action="version", version="%(prog)s {}".format(__version__),
                        help="Print version and exit")
    args = parser.parse_args()
    score_variants(args.model, args.input, args.fasta, args.output, atac_path=args.atac, window=args.window,
                   n_null=args.null, null_bed=args.null_bed, batch_size=args.batch_size, seed=args.seed)
    print(f"Model path: {os.path.abspath(args.model)}")
    print(f"Input: {os.path.abspath(args.input)}")
    print(f"Output path: {os.path.abspath(args.output)}")


if __name__ == '__main__':
    main()
