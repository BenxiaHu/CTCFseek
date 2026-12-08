#!/usr/bin/env python
"""directed in-silico evolution of synthetic CTCF sites with the DNA + motif CTCFSeek
model (no ATAC). The model predicts every 10-bp bin of its input, so the designed core is scored directly.

One bin reads the DNA from 10*i - reach to 10*i + 9 + reach, with reach = (receptive field - 1) / 2 plus half of
the motif scanner = 523 + 7 = 530 bp for the DNA + motif model. A core of at least 2 * reach + 10 = 1070 bp
therefore has bins that depend on nothing but the core (--score independent, the default; 14 bins for 1,200 bp).
A shorter core cannot be scored independently of its flanks; the script says so and then relies on:
  * the core evolved in --backgrounds independent flanks at once, aggregated with --aggregate worst;
  * every background screened: a random core is inserted and the background is rejected unless the predicted
    probability stays below --bg-max-prob everywhere in the window;
  * backgrounds that are random sequence, or real CTCF-free genomic loci with --fasta (+ --exclude-bed).
Each round scores the core and every single-base substitution (3 x design-len) and keeps the best one; the
sequence after every accepted mutation is written to the trajectory, a weak-to-strong (or strong-to-weak) ladder.
The evolution stops after --rounds mutations, or earlier when no substitution improves the objective.

Outputs (prefix from --output): <output>.fa, <output>_backgrounds.fa, <output>_trajectory.bed, <output>_controls.bed
  <output>_controls.bed has one row per sequence and set: design, design_shuffled (same bases, order shuffled),
  random_core (the floor) and background_only. cpm_heldout_* are scored in flanks that the evolution never saw."""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from CTCFseek.CTCFseek import BIN, CODE, MAIN_CHROMS, load_model, one_hot_encode, run_windows
from CTCFseek._version import __version__

LETTERS = np.array(list("ACGT"))
MIN_GAIN = 1e-6                                    # a mutation must beat the current sequence by more than this


def reach_bp(model):
    """bp on each side of a base that can still change a bin: half the receptive field, plus half of the
    motif scanner (it is applied to the DNA before the first convolution) when the model uses it."""
    half = (model.receptive_field - 1) // 2
    if model.use_motif:
        half += (model.motif_bank.conv.kernel_size[0] - 1) // 2
    return half


def base_probs(gc):
    return np.array([(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2])          # A, C, G, T


def random_codes(rng, shape, gc):
    return rng.choice(4, size=shape, p=base_probs(gc)).astype(np.uint8)


def to_seq(codes):
    return "".join(LETTERS[np.asarray(codes)])


def read_starts(path, want_len):
    """FASTA or two-column bed (name, sequence); every sequence must be exactly want_len bp."""
    with open(path) as fh:
        text = fh.read()
    names, seqs = [], []
    if text.lstrip().startswith(">"):
        for block in text.split(">")[1:]:
            head, *rest = block.splitlines()
            names.append(head.split()[0])
            seqs.append("".join(rest).strip().upper())
    else:
        for line in text.splitlines():
            if line.strip():
                n, s = line.split("\t")[:2]
                names.append(n)
                seqs.append(s.strip().upper())
    code = {b: i for i, b in enumerate("ACGT")}
    out = []
    for n, s in zip(names, seqs):
        if len(s) != want_len:
            raise SystemExit(f"{n}: {len(s)} bp, but --design-len is {want_len}")
        if set(s) - set("ACGT"):
            raise SystemExit(f"{n}: only A, C, G and T are allowed")
        out.append([code[b] for b in s])
    return names, np.array(out, np.uint8)


def scored_bins(model, start, design_len, mode):
    """Bins [lo, hi) to score, and how many bins are flank-independent.
    Bin i reads bases 10*i - reach .. 10*i + 9 + reach; it is flank-independent when all of them lie in the core."""
    reach = reach_bp(model)
    nb = model.input_length // BIN
    end = start + design_len
    indep = [i for i in range(nb) if BIN * i - reach >= start and BIN * i + BIN - 1 + reach < end]
    over = [i for i in range(nb) if BIN * i + BIN > start and BIN * i < end]
    use = indep if (mode == "independent" and indep) else over
    return (min(use), max(use) + 1), len(indep)


def score(model, device, cores, bgs, start, bins, batch_size):
    """cores (N, Lc) put into each of the K backgrounds (K, L) -> per-background maximum probability and
    maximum CPM over the scored bins, both (K, N)."""
    n, Lc = cores.shape
    win = np.repeat(bgs, n, axis=0)                                        # row k * n + i = background k, core i
    win[:, start:start + Lc] = np.tile(cores, (len(bgs), 1))
    p, c = run_windows(model, device, win, None, batch_size)
    lo, hi = bins
    return p[:, lo:hi].max(1).reshape(len(bgs), n), c[:, lo:hi].max(1).reshape(len(bgs), n)


def aggregate_scores(v, how, direction):
    """(K, N) scores of N candidates in K backgrounds -> (N,)."""
    if how == "mean":
        return v.mean(0)
    return v.min(0) if direction == "max" else v.max(0)                    # worst case


@torch.no_grad()
def motif_best(model, device, cores, bgs, start, batch_size=64):
    """Best score of the model's CTCF motif scanner inside the core (consensus = 1)."""
    if not model.use_motif:
        return np.full(len(cores), np.nan)
    win = np.repeat(bgs[:1], len(cores), axis=0)
    win[:, start:start + cores.shape[1]] = cores
    out = []
    for i in range(0, len(win), batch_size):
        x = torch.from_numpy(one_hot_encode(win[i:i + batch_size])).to(device)
        s = model.motif_bank(x)[:, :, start:start + cores.shape[1]]
        out.append(s.amax(2).amax(1).cpu().numpy())
    return np.concatenate(out)


def read_exclusions(bed_path, contigs):
    """BED / narrowPeak -> {chrom: (starts, ends)} of the regions that backgrounds must not overlap."""
    bed = pd.read_csv(bed_path, sep="\t", header=None, usecols=[0, 1, 2], comment="#", dtype={0: str})
    return {c: (g[1].to_numpy(), g[2].to_numpy()) for c, g in bed.groupby(0) if c in contigs}


def genomic_candidates(fa, chroms, n, L, rng, excl):
    """Random L-bp loci with no N and no overlap with the excluded regions."""
    sizes = np.array([len(fa[c]) for c in chroms], float)
    out = []
    while len(out) < n:
        c = chroms[int(rng.choice(len(chroms), p=sizes / sizes.sum()))]
        s = int(rng.integers(L, len(fa[c]) - 2 * L))
        if c in excl and ((excl[c][0] < s + L) & (excl[c][1] > s)).any():
            continue
        codes = CODE[np.frombuffer(fa[c][s:s + L].upper().encode("ascii"), np.uint8)]
        if (codes == 4).any():
            continue
        out.append((f"{c}:{s + 1}-{s + L}", codes))
    return out


def make_backgrounds(model, device, n, rng, tag, start, design_len, gc, bg_max_prob, batch_size,
                     fa=None, excl=None):
    """Screened backgrounds: a random core is inserted and the background is kept only if the model predicts
    essentially no binding anywhere in the window. Random sequence, or genomic loci when `fa` is given."""
    L = model.input_length
    chroms = []
    if fa is not None:
        pool = sorted(excl) if excl else [c for c in MAIN_CHROMS if c in fa.keys()]
        chroms = [c for c in pool if len(fa[c]) > 3 * L]
        if not chroms:
            raise SystemExit("no chromosome in the FASTA is long enough to draw backgrounds from")
    names, kept, tried = [], [], 0
    while len(kept) < n:
        if tried > 50 * n:
            raise SystemExit(f"could not find {n} CTCF-free backgrounds; relax --bg-max-prob")
        batch = max(n - len(kept), 8)
        if fa is not None:
            cand = genomic_candidates(fa, chroms, batch, L, rng, excl or {})
            nm, arr = [x[0] for x in cand], np.array([x[1] for x in cand], np.uint8)
        else:
            arr = random_codes(rng, (batch, L), gc)
            nm = [f"random_bg_{tried + i + 1}" for i in range(batch)]
        tried += batch
        probe = arr.copy()
        probe[:, start:start + design_len] = random_codes(rng, (batch, design_len), gc)
        p, _ = run_windows(model, device, probe, None, batch_size)          # the whole window must be quiet
        for i in np.flatnonzero(p.max(1) < bg_max_prob)[:n - len(kept)]:
            names.append(f"{tag}_{len(kept) + 1}:{nm[i]}")
            kept.append(arr[i])
    return names, np.array(kept, np.uint8)


def single_substitutions(core, rng, mut_per_round=0):
    """The core itself (row 0), then its 3 * len(core) single-base substitutions (or a random subset)."""
    n = len(core)
    alt = ((core[:, None].astype(np.int16) + np.arange(1, 4)) % 4).astype(np.uint8).ravel()   # the 3 other bases
    cand = np.repeat(core[None], 3 * n, axis=0)
    cand[np.arange(3 * n), np.repeat(np.arange(n), 3)] = alt
    if mut_per_round and len(cand) > mut_per_round:
        cand = cand[rng.choice(len(cand), mut_per_round, replace=False)]
    return np.vstack([core[None], cand])


def snapshot(rnd, codes, p, c, objective_value, direction):
    """One trajectory row; p and c are the probability and CPM of this sequence in each background (K,)."""
    return {"round": rnd, "objective": float(objective_value), "prob_mean": float(p.mean()),
            "prob_worst": float(p.min() if direction == "max" else p.max()),
            "cpm_mean": float(c.mean()), "cpm_sd": float(c.std()), "seq": to_seq(codes)}


def evolve(model, device, core, bgs, start, bins, rounds, direction, objective, aggregate_mode,
           mut_per_round, batch_size, rng):
    """Greedy evolution of one core. Returns the final core and the trajectory: row `round` = the sequence after
    `round` accepted mutations (round 0 = the starting core). Stops after `rounds` mutations, or when no single
    substitution improves the objective by more than MIN_GAIN."""
    sign = 1.0 if direction == "max" else -1.0
    traj = []
    for rnd in range(rounds + 1):
        cand = single_substitutions(core, rng, mut_per_round)
        p, c = score(model, device, cand, bgs, start, bins, batch_size)
        v = aggregate_scores(c if objective == "cpm" else p, aggregate_mode, direction)
        traj.append(snapshot(rnd, cand[0], p[:, 0], c[:, 0], v[0], direction))
        j = int(np.argmax(sign * v))
        if rnd == rounds or sign * (v[j] - v[0]) <= MIN_GAIN:
            break
        core = cand[j]
    return core, traj


def control_table(model, device, thr, names, finals, bgs, vgs, bg_names, start, bins, n_random, gc,
                  batch_size, rng):
    """Scores of the designs and of their controls, in the evolution backgrounds and in the held-out ones."""
    design_len = finals.shape[1]
    shuf = np.array([rng.permutation(c) for c in finals], np.uint8)
    rand = random_codes(rng, (n_random, design_len), gc)
    sets = (("design", names, finals),
            ("design_shuffled", [f"{n}_shuf" for n in names], shuf),
            ("random_core", [f"random_{i + 1:02d}" for i in range(len(rand))], rand))
    rows = []
    for tag, nm, cs in sets:
        p_e, c_e = score(model, device, cs, bgs, start, bins, batch_size)
        c_h = score(model, device, cs, vgs, start, bins, batch_size)[1] if len(vgs) else None
        mot = motif_best(model, device, cs, bgs, start, batch_size)
        for i, n in enumerate(nm):
            rows.append({"name": n, "set": tag, "prob_mean": float(p_e[:, i].mean()),
                         "prob_worst": float(p_e[:, i].min()), "cpm_mean": float(c_e[:, i].mean()),
                         "cpm_sd": float(c_e[:, i].std()),
                         "cpm_heldout_mean": float(c_h[:, i].mean()) if c_h is not None else np.nan,
                         "cpm_heldout_sd": float(c_h[:, i].std()) if c_h is not None else np.nan,
                         "motif_best": float(mot[i]),
                         "n_bg_called": int((p_e[:, i] >= thr).sum()),      # backgrounds in which a site is called
                         "seq": to_seq(cs[i])})
    empty = random_codes(rng, (len(bgs), design_len), gc)                  # background + neutral core = floor
    p0, c0 = score(model, device, empty, bgs, start, bins, batch_size)
    for i, n in enumerate(bg_names):
        rows.append({"name": n, "set": "background_only", "prob_mean": float(p0[i].mean()),
                     "prob_worst": float(p0[i].min()), "cpm_mean": float(c0[i].mean()), "cpm_sd": np.nan,
                     "motif_best": np.nan, "n_bg_called": 0, "seq": ""})
    return pd.DataFrame(rows)


def write_outputs(out, ctl, bg_names, bgs, vg_names, vgs, traj_rows, direction, objective):
    """<out>.fa (the designs), <out>_backgrounds.fa, <out>_trajectory.bed, <out>_controls.bed."""
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(f"{out}.fa", "w") as fh:
        for r in ctl[ctl["set"] == "design"].itertuples(index=False):
            fh.write(f">{r.name} direction={direction} objective={objective} cpm_mean={r.cpm_mean:.3f} "
                     f"cpm_sd={r.cpm_sd:.3f} cpm_heldout={r.cpm_heldout_mean:.3f} "
                     f"prob_worst={r.prob_worst:.4f} motif_best={r.motif_best:.3f}\n{r.seq}\n")
    with open(f"{out}_backgrounds.fa", "w") as fh:
        for n, b in list(zip(bg_names, bgs)) + list(zip(vg_names, vgs)):
            fh.write(f">{n}\n{to_seq(b)}\n")
    pd.DataFrame(traj_rows).to_csv(f"{out}_trajectory.bed", sep="\t", index=False)
    ctl.to_csv(f"{out}_controls.bed", sep="\t", index=False)


def design(model_path, out, n=10, design_len=1200, rounds=40, direction="max", objective="cpm",
           score_mode="independent", n_backgrounds=4, aggregate_mode="worst", n_verify=4, bg_max_prob=0.1,
           fasta_path=None, exclude_bed=None, start_path=None, gc=0.41, mut_per_round=0, n_random=50,
           batch_size=128, seed=0):
    """
    Evolve n synthetic cores of design_len bp towards the strongest (direction='max') or the weakest ('min')
    predicted CTCF binding, and write the designs and their controls to the prefix `out`.
    """
    model, device, kind, thr = load_model(model_path)
    if model.use_atac:
        raise SystemExit("This model needs an ATAC track, which a synthetic sequence does not have. "
                         "Use runs/ctcf_v5_L5000/control_no_atac/best_model.pt")
    L = model.input_length
    if design_len % BIN or design_len > L - 2 * BIN:
        raise SystemExit(f"--design-len must be a multiple of {BIN} and well below {L}")
    rng = np.random.default_rng(seed)
    start = ((L - design_len) // 2 // BIN) * BIN                           # core centred, on the bin grid
    bins, n_indep = scored_bins(model, start, design_len, score_mode)
    reach = reach_bp(model)
    span = 2 * reach + BIN
    print(f"context {L} bp; reach {reach} bp each side -> one bin depends on {span} bp; design {design_len} bp; "
          f"{n_indep} flank-independent bins; scoring bins {bins[0]}-{bins[1] - 1}")
    if not n_indep:
        print(f"  each scored bin still contains {100 * max(span - design_len, 0) / span:.0f}% flanking sequence; "
              f"relying on {n_backgrounds} independent backgrounds ({aggregate_mode})")

    fa, excl = None, {}
    if fasta_path:
        import pyfaidx
        fa = pyfaidx.Fasta(fasta_path, as_raw=True)
        if exclude_bed:
            excl = read_exclusions(exclude_bed, set(fa.keys()))
    bg_names, bgs = make_backgrounds(model, device, n_backgrounds, rng, "evo", start, design_len, gc,
                                     bg_max_prob, batch_size, fa, excl)
    vg_names, vgs = [], np.empty((0, L), np.uint8)
    if n_verify:
        vg_names, vgs = make_backgrounds(model, device, n_verify, rng, "held", start, design_len, gc,
                                         bg_max_prob, batch_size, fa, excl)

    if start_path:
        names, cores = read_starts(start_path, design_len)
    else:
        names = [f"design_{i + 1:02d}" for i in range(n)]
        cores = random_codes(rng, (n, design_len), gc)

    finals, traj_rows = [], []
    for name, core in zip(names, cores):
        best, traj = evolve(model, device, core, bgs, start, bins, rounds, direction, objective, aggregate_mode,
                            mut_per_round, batch_size, rng)
        finals.append(best)
        traj_rows += [{"design": name, **r} for r in traj]
        print(f"{name}: {traj[0]['objective']:.3f} -> {traj[-1]['objective']:.3f} in {len(traj) - 1} mutations "
              f"(prob worst {traj[-1]['prob_worst']:.3f}, cpm {traj[-1]['cpm_mean']:.2f} +/- "
              f"{traj[-1]['cpm_sd']:.2f})", flush=True)
    finals = np.array(finals, np.uint8)

    ctl = control_table(model, device, thr, names, finals, bgs, vgs, bg_names, start, bins, n_random, gc,
                        batch_size, rng)
    write_outputs(out, ctl, bg_names, bgs, vg_names, vgs, traj_rows, direction, objective)
    print(ctl.groupby("set")[["prob_worst", "cpm_mean", "cpm_sd", "cpm_heldout_mean", "motif_best"]]
          .median().to_string())
    print(f"\n{out}.fa  {out}_trajectory.bed  {out}_controls.bed  {out}_backgrounds.fa")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True,
                        help="DNA + motif checkpoint")
    parser.add_argument("--output", required=True, help="output prefix")
    parser.add_argument("--n", type=int, default=10, help="number of designs (ignored with --start FILE)")
    parser.add_argument("--design-len", type=int, default=1200,
                        help="bp to design; multiple of 10. >= 1070 gives flank-independent scored bins")
    parser.add_argument("--rounds", type=int, default=40,
                        help="maximum number of accepted mutations (each round tests all 3 x design-len)")
    parser.add_argument("--direction", default="max", choices=["max", "min"])
    parser.add_argument("--objective", default="cpm", choices=["cpm", "prob"],
                        help="cpm = predicted ChIP CPM (strength, does not saturate); prob = binding probability")
    parser.add_argument("--score", default="independent", choices=["independent", "overlap"],
                        help="independent = only bins whose whole reach lies inside the core (if there are any)")
    parser.add_argument("--backgrounds", type=int, default=4, help="flanks the core is evolved in")
    parser.add_argument("--aggregate", default="worst", choices=["worst", "mean"],
                        help="how the backgrounds are combined; no effect when the scored bins are independent")
    parser.add_argument("--verify-backgrounds", type=int, default=4, help="held-out flanks used only for scoring")
    parser.add_argument("--bg-max-prob", type=float, default=0.1)
    parser.add_argument("--fasta", default=None, help="hg38: use real CTCF-free loci as flanks")
    parser.add_argument("--exclude-bed", default=None, help="e.g. chip/K562/ctcf_all.narrowPeak")
    parser.add_argument("--start", default=None, help="FASTA/BED of starting cores (for --direction min)")
    parser.add_argument("--gc", type=float, default=0.41)
    parser.add_argument("--mut-per-round", type=int, default=0, help="0 = every single-base substitution")
    parser.add_argument("--n-random", type=int, default=50, help="random cores scored as the floor")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("-V", "--version", action="version", version="%(prog)s {}".format(__version__),
                        help="Print version and exit")
    args = parser.parse_args()
    design(args.model, args.output, n=args.n, design_len=args.design_len, rounds=args.rounds,
           direction=args.direction, objective=args.objective, score_mode=args.score,
           n_backgrounds=args.backgrounds, aggregate_mode=args.aggregate, n_verify=args.verify_backgrounds,
           bg_max_prob=args.bg_max_prob, fasta_path=args.fasta, exclude_bed=args.exclude_bed,
           start_path=args.start, gc=args.gc, mut_per_round=args.mut_per_round, n_random=args.n_random,
           batch_size=args.batch_size, seed=args.seed)
    print(f"Model path: {os.path.abspath(args.model)}")
    print(f"Output prefix: {os.path.abspath(args.output)}")

if __name__ == '__main__':
    main()
