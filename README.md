# CTCFseek

CTCFseek is a deep learning framework for predicting CTCF binding probabilities and CTCF ChIP-seq signal, interpreting genetic variants, and designing synthetic DNA sequences with desired predicted CTCF binding activity. It integrates genomic DNA, an embedded trainable CTCF motif scanner, and optional ATAC-seq accessibility signals to make predictions at 10-bp resolution.

## Overview

| Application | Command | Description |
|---|---|---|
| CTCF binding prediction | `CTCFseek` | Predict binding probabilities, binding sites, and ChIP-seq signal for genomic regions, chromosomes, or DNA sequences. |
| Genetic variant effect prediction | `CTCFseek_variant` | Compare reference and alternative alleles and quantify their predicted effects on CTCF binding. |
| De novo sequence design | `CTCFseek_denovo` | Optimize synthetic DNA sequences to increase or decrease predicted CTCF binding through in silico directed evolution. |

## Installation

Python 3.12+ is recommended. Install a PyTorch build appropriate for your CPU or GPU if necessary.

```bash
git clone https://github.com/BenxiaHu/CTCFseek.git
cd CTCFseek
python -m pip install .
```

Verify the installation:

```bash
CTCFseek --help
CTCFseek_variant --help
CTCFseek_denovo --help
CTCFseek --version
```

CPU and CUDA are supported; CUDA is selected automatically when available. The commands are installed together as part of the same Python package.

## Pretrained models

| Model | Inputs | Binding prediction | Variant analysis | De novo design |
|---|---|---|---|---|
| `CTCFseek_dna_atac_motif_best_model.pt` | DNA + ATAC + motif | Yes | Yes (SNVs only) | No |
| `CTCFseek_dna_atac_best_model.pt` | DNA + ATAC | Yes | Yes | No |
| `CTCFseek_dna_motif_best_model.pt` | DNA + motif | Yes | Yes | Yes |

Use the appropriate trained checkpoint with `--model`. The examples below assume the checkpoints are available in `models/`; if a checkpoint is not distributed with the repository, supply its local path. Motif weights are embedded in the motif-enabled checkpoints; no external JASPAR file is needed during inference. The original ATAC-enabled model was trained on K562 (hg38).

## 1. CTCF binding prediction

### Input data

- Reference genome: FASTA, with chromosome names matching the ATAC bigWig when used.
- ATAC-seq: CPM-normalized bigWig, required for ATAC-enabled checkpoints only. For example, generate a 1-bp track from BAM using deepTools:

  ```bash
  bamCoverage -b ATAC.bam -o ATAC.cpm.bw \
    --Offset 1 --binSize 1 --normalizeUsing CPM --ignoreForNormalization chrM
  ```

- BED: headerless, tab-delimited, zero-based half-open chromosome/start/end, optionally a region ID. Use valid reference coordinates.
- Sequence input: headerless, two-column BED containing a sequence ID and DNA sequence; requires a no-ATAC checkpoint.

### Predict selected genomic regions

```bash
CTCFseek --model models/CTCFseek_dna_atac_motif_best_model.pt \
  --input examples/example_regions.bed --fasta /path/hg38.fa \
  --atac /path/sample.atac.cpm.bw --output predictions.bed
```

To predict binding from genomic DNA without ATAC-seq:

```bash
CTCFseek --model models/CTCFseek_dna_motif_best_model.pt \
  --input examples/example_regions.bed --fasta /path/hg38.fa \
  --output predictions_dna.bed
```

Output columns: `chrom`, `start`, `end`, `peakid`, `probability` (maximum bin probability), `prediction` (thresholded region call), `n_sites`, `site_positions` (zero-based summit coordinates), `max_pred_cpm`. Bins overlapping region boundaries are included. Example coordinates are illustrative, not validated binding sites.

### Predict user-provided DNA sequences

The input is a headerless BED with two tab-separated columns: sequence ID and DNA sequence. For example:

```text
seq1	ACGTACG...TACGT
seq2	TGCATGC...ATGCA
```

```bash
CTCFseek --model models/CTCFseek_dna_motif_best_model.pt \
  --input sequences.bed --output sequence_predictions.bed
```

No reference FASTA or ATAC track is needed.  
Sequences are evaluated as isolated fragments, without genomic flanks.  
Very short sequences have incomplete sequence context.  
Output includes `peakid`, `fasta`, `probability`, `prediction`, `n_sites`, `site_positions` (zero-based positions within the sequence), and `max_pred_cpm`.

### Predict chromosome-wide tracks

```bash
CTCFseek --model models/CTCFseek_dna_atac_motif_best_model.pt \
  --chroms chr1,chr8,chr21 --fasta /path/hg38.fa \
  --atac /path/sample.atac.cpm.bw --output results --batch-size 16
```

Use `--chroms all` for chr1–22 and chrX, or `--chroms test` for chr1, chr8, and chr21.

Outputs:

- `pred_ctcf_cpm_10bp.bw`: predicted ChIP-seq CPM track at 10-bp resolution. Zero intervals are omitted and adjacent equal values are merged after rounding to two decimals.
- `pred_ctcf_sites.narrowPeak`: predicted binding sites. The score (column 5) is peak binding probability multiplied by 1,000 and rounded; `signalValue` (column 7) is maximum predicted ChIP-seq CPM within the site. `pValue` and `qValue` are unavailable (`-1`).

These are predictions, not experimental peak calls. Whole-chromosome inference may require substantial RAM and GPU memory; reduce batch size for GPU memory constraints.

### CLI options

| Argument | Description | Default |
|---|---|---|
| `--model` | Trained model checkpoint | Required |
| `--input` | BED or two-column sequence BED | Choose one of `--input` and `--chroms` |
| `--chroms` | Chromosome list, `all`, or `test` | Choose one of `--input` and `--chroms` |
| `--output` | Output BED file or chromosome output directory | Required |
| `--fasta` | Reference FASTA for genomic inference | None |
| `--atac` | ATAC CPM bigWig for ATAC-enabled models | None |
| `--threshold` | Override checkpoint binding threshold | Checkpoint threshold |
| `--edge` | Bases discarded on each side of tiled genomic windows | One-quarter of model context |
| `--batch-size` | Inference batch size | 64 |
| `-V`, `--version` | Print package version | — |

## 2. Genetic variant effect prediction

`CTCFseek_variant` predicts CTCF binding for matched reference and alternative allele windows and quantifies the effects of variants on predicted binding probability, ChIP-seq CPM, and motif score.  
It supports SNVs and indels with the DNA + motif model; ATAC-enabled scoring is restricted to SNVs.

### Input format

A headerless, tab-separated file with four required columns and an optional variant ID:

```text
chrom  pos  ref  alt  [id]
```

Here, `pos` is a **1-based** genomic coordinate (unlike BED). REF must match the reference FASTA, and alleles must contain only A/C/G/T. Split multiallelic VCF records before conversion. For example:

```bash
bcftools norm -m -any input.vcf -Ov -o split.vcf
awk 'BEGIN{OFS="\t"} !/^#/ {print $1,$2,$4,$5,$3}' split.vcf > variants.bed
```

### Predict sequence-dependent variant effects (no ATAC required)

```bash
CTCFseek_variant --model models/CTCFseek_dna_motif_best_model.pt \
  --input variants.bed --fasta /path/hg38.fa \
  --output variant_effects.bed --window 100 --null 2000
```

### Predict variant effects with chromatin accessibility

```bash
CTCFseek_variant --model models/CTCFseek_dna_atac_motif_best_model.pt \
  --input variants.bed --fasta /path/hg38.fa \
  --atac /path/sample.atac.cpm.bw \
  --output variant_effects_atac.bed --window 100 --null 2000
```

This mode uses the same accessibility track for both alleles and therefore estimates sequence effects conditional on fixed accessibility, not allele-specific accessibility changes. Compare it with sequence-only predictions. The direction and magnitude of any bias are not established by the software.

### Null distribution and interpretation

The program centers each variant in the model's input window (5,000 bp for the described checkpoint). It reports two complementary measures:

- Site-level: differences between maximum predicted binding probabilities and CPM values in the local region around the variant (`--window`, default ±100 bp, evaluated on the bin grid). A nearby stronger site may mask an effect.
- Bin-level: signed differences between corresponding bins across the variant's receptive-field reach; the bin with the largest absolute change is reported. For indels, downstream sequence coordinates shift, so bin-level effects must be interpreted cautiously.

Random SNVs provide an empirical comparison distribution. By default, they are sampled from the chromosomes represented in the input. For variants within CTCF peaks, a peak-restricted null may provide a more appropriate baseline:

```bash
CTCFseek_variant --model models/CTCFseek_dna_motif_best_model.pt \
  --input variants.bed --fasta /path/hg38.fa \
  --null 2000 --null-bed /path/ctcf_peaks.narrowPeak \
  --output variant_effects_peak_null.bed
```

### Main output columns

| Column(s) | Description |
|---|---|
| `chrom`, `pos`, `ref`, `alt`, `id`, `set` | Variant identity; `set` distinguishes input variants from null SNVs. |
| `variant_type`, `genome_ref`, `ref_matches_genome`, `status` | Allele type and reference/allele validation. Invalid records are not scored. |
| `prob_ref`, `prob_alt` | Maximum predicted binding probability in the local window for each allele. |
| `delta_prob` | `prob_alt - prob_ref`. |
| `delta_prob_bin_max` | Signed probability difference at the bin with the largest absolute change. |
| `offset_prob_bin_max` | Position of that bin's center relative to the variant (bp). |
| `prob_ref_centre`, `prob_alt_centre` | Predicted probability in the central bin. |
| `cpm_ref`, `cpm_alt` | Maximum predicted ChIP-seq CPM in the local window. |
| `log2fc_cpm` | log2((cpm_alt + 1) / (cpm_ref + 1)). |
| `delta_cpm_bin_max` | Signed CPM difference at the bin with the largest absolute CPM change. |
| `motif_ref`, `motif_alt`, `delta_motif` | Maximum motif scores near the variant and their difference. |
| `bound_ref`, `bound_alt` | Thresholded site calls for each allele. |
| `null_percentile`, `null_percentile_bin_max` | Empirical percentiles (0–100) of absolute probability effects relative to null SNVs. |

Positive signed effects indicate increased predicted binding or signal, and negative effects indicate decreased predicted binding or signal. Null percentiles are not p-values or FDR-adjusted significance measures. Results are sorted by absolute `delta_prob_bin_max` in descending order.

### CLI options

| Argument | Description | Default |
|---|---|---|
| `--model` | Trained checkpoint | Required |
| `--input` | Variant BED | Required |
| `--fasta` | Reference FASTA | Required |
| `--output` | Output BED file | Required |
| `--atac` | ATAC/DNase CPM bigWig (ATAC-enabled model, SNVs only) | None |
| `--window` | Local site-level window on either side of the variant (bp) | 100 |
| `--null` | Number of random null SNVs; 0 disables null sampling | 2000 |
| `--null-bed` | BED/narrowPeak regions for restricted null sampling | None |
| `--batch-size` | Batch size | 64 |
| `--seed` | Random seed | 0 |
| `-V`, `--version` | Print package version | — |

## 3. De novo CTCF binding sequence design

`CTCFseek_denovo` uses in silico directed evolution to generate or modify DNA sequences with stronger or weaker predicted CTCF binding.  
It uses a DNA + motif model without ATAC-seq and does not require a reference genome when random backgrounds are used.

### Design sequences with stronger predicted binding

```bash
CTCFseek_denovo --model models/CTCFseek_dna_motif_best_model.pt \
  --output results/strong_ctcf \
  --n 10 --design-len 1200 --rounds 40 \
  --direction max --objective cpm \
  --backgrounds 4 --verify-backgrounds 4 --batch-size 128
```

### Design sequences with weaker predicted binding

Supply starting sequences in FASTA or a headerless two-column BED (sequence ID and sequence). Each starting sequence must contain only A/C/G/T and have exactly `--design-len` bases.

```bash
CTCFseek_denovo --model models/CTCFseek_dna_motif_best_model.pt \
  --start starting_sequences.fa --output results/weak_ctcf \
  --design-len 1200 --rounds 40 --direction min --objective cpm
```

When `--start` is provided, the number of input sequences determines the number of designs, overriding `--n`.

### Use genomic backgrounds (optional)

By default, the program generates random backgrounds and screens them for low predicted CTCF binding. To sample genomic backgrounds instead, provide a reference FASTA and optionally exclude known binding regions:

```bash
CTCFseek_denovo --model models/CTCFseek_dna_motif_best_model.pt \
  --fasta /path/hg38.fa --exclude-bed /path/ctcf_peaks.narrowPeak \
  --output results/genomic_background_designs \
  --design-len 1200 --direction max --objective cpm
```

Backgrounds are retained only if the predicted binding probability remains below `--bg-max-prob` throughout the window after inserting a random core. This is model-based screening, not experimental confirmation of absent binding.

### Optimization and sequence context

The designed core is centered in the model's input window (5,000 bp for the described checkpoint). For the DNA + motif model described in the script, the receptive-field reach is 530 bp on either side of a 10-bp output bin. Thus, a bin requires 1,070 bp of DNA context.

- With a 1,200-bp core, 14 output bins are entirely determined by the core, independent of the flanking sequence.
- `--score independent` (default) uses these flank-independent bins when available. If the core is too short, it falls back to all overlapping bins.
- `--score overlap` uses every bin overlapping the designed core, including bins that depend on flanks.
- When flanks influence the objective, the core is evaluated in multiple screened backgrounds; by default the worst-case score across backgrounds is optimized (minimum for maximization, maximum for minimization).

At each round, the program compares the current core against all three possible single-base substitutions at each position (or a random subset with `--mut-per-round`). The best improving substitution is accepted. The search stops at the requested number of accepted mutations or when no evaluated substitution improves the objective sufficiently. This greedy procedure seeks locally optimized sequences and does not guarantee a global optimum.

Use `--objective cpm` to optimize peak predicted ChIP-seq signal or `--objective prob` to optimize peak predicted binding probability. Independent held-out backgrounds and random/shuffled controls provide model-based checks of the designs, not independent experimental validation.

### Output files

`--output` specifies a **file prefix**, not a single output file. For `--output results/strong_ctcf`, the program generates:

| Output | Description |
|---|---|
| `results/strong_ctcf.fa` | Final designed sequences with predicted scores in the FASTA headers. |
| `results/strong_ctcf_backgrounds.fa` | Evolution and held-out background sequences. |
| `results/strong_ctcf_trajectory.bed` | Starting sequence and each accepted mutation, including objective, predicted probability, CPM, and sequence. |
| `results/strong_ctcf_controls.bed` | Final designs, composition-matched shuffled designs, random cores, and background-only controls, with model scores. |

Important columns in the controls table include `prob_mean`, `prob_worst`, `cpm_mean`, `cpm_sd`, `cpm_heldout_mean`, `cpm_heldout_sd`, `motif_best`, `n_bg_called`, and `seq`. Held-out CPM values describe scores in backgrounds not used for evolution. In the controls table and final FASTA headers, `prob_worst` is the minimum probability across evolution backgrounds, including for `--direction min`; the trajectory instead uses a direction-specific worst-case probability. The `background_only` rows summarize random-core evaluations and their `n_bg_called` is a fixed placeholder of 0, not a measured threshold count.

### CLI options

| Argument | Description | Default |
|---|---|---|
| `--model` | DNA + motif checkpoint without ATAC | Required |
| `--output` | Output file prefix | Required |
| `--n` | Number of designs (ignored with `--start`) | 10 |
| `--design-len` | Designed core length (bp), multiple of 10 | 1200 |
| `--rounds` | Maximum number of accepted substitutions | 40 |
| `--direction` | `max` or `min` predicted binding objective | `max` |
| `--objective` | `cpm` or `prob` | `cpm` |
| `--score` | `independent` or `overlap` scoring bins | `independent` |
| `--backgrounds` | Number of evolution backgrounds | 4 |
| `--aggregate` | `worst` or `mean` across backgrounds | `worst` |
| `--verify-backgrounds` | Number of held-out backgrounds (0 disables) | 4 |
| `--bg-max-prob` | Maximum allowed probability threshold for background screening | 0.1 |
| `--fasta` | Reference FASTA for genomic backgrounds | None |
| `--exclude-bed` | BED/narrowPeak regions to exclude from genomic backgrounds | None |
| `--start` | Starting sequences (FASTA or two-column BED) | None |
| `--gc` | Expected GC fraction for random sequence generation (not a constraint on final designs) | 0.41 |
| `--mut-per-round` | Number of sampled substitutions per round; 0 evaluates all | 0 |
| `--n-random` | Number of random control cores | 50 |
| `--batch-size` | Inference batch size | 128 |
| `--seed` | Random seed | 0 |
| `-V`, `--version` | Print package version | — |

De novo optimization can be computationally intensive, especially with long cores and multiple backgrounds. Reduce `--mut-per-round` to a positive number to sample substitutions rather than evaluating every candidate; this trades search coverage for speed. Reduce `--batch-size` if GPU inference memory is limiting. Candidate arrays may also require substantial CPU RAM.

## Model architecture and performance

### Model architecture

CTCFseek integrates genomic DNA sequences, optional ATAC-seq accessibility signals, and an embedded trainable CTCF motif scanner to predict CTCF binding probabilities and ChIP-seq signal at 10-bp resolution.

<p align="center">
  <img src="image/model.png" width="800" alt="CTCFseek model architecture">
</p>

<p align="center">
  <em>Figure 1. Deep learning architecture of CTCFseek.</em>
</p>

### Model performance

The model was trained on K562 cells and evaluated on held-out chromosomes (chr1, chr8, and chr21).

| Model | AUPRC | Pearson's r |
|---|---|---:|
| DNA+ATAC+Motif | 0.8490 | 0.8576 |
| DNA+ATAC | 0.8440 | 0.8492 |
| DNA+Motif | 0.7586 | 0.7832 |

### Cross-cell-type evaluation

### Cross-cell-type performance

The DNA+ATAC+Motif model trained on K562 was applied to HepG2 and
GM12878 using ATAC-seq data from the corresponding target cell type.
Performance was evaluated on both held-out chromosomes and all
evaluated chromosomes.

#### Held-out chromosomes

Evaluation was restricted to chr1, chr8, and chr21, which were
excluded from K562 model training and validation. This evaluation
assesses generalization to both unseen cell types and unseen
chromosomes.

| Target cell type | Model | AUPRC | Pearson's r |
|---|---|---:|---:|
| HepG2 | DNA+ATAC+Motif | 0.747271 | 0.794579 |
| GM12878 | DNA+ATAC+Motif | 0.896777 | 0.834667 |

#### All chromosomes

The same K562-trained model was also evaluated across all evaluated
chromosomes (chr1-chr22 and chrX) in each target cell type.

| Target cell type | Model | AUPRC | Pearson's r |
|---|---|---:|---:|
| HepG2 | DNA+ATAC+Motif | 0.751862 | 0.792862 |
| GM12878 | DNA+ATAC+Motif | 0.902999 | 0.834021 |

The all-chromosome evaluation summarizes performance across each
target cell type's genome, including chromosomes used during K562
training. The held-out-chromosome evaluation provides a separate
assessment of generalization to unseen genomic regions.

AUPRC measures bin-level CTCF binding classification performance.
Pearson's r measures agreement between predicted and observed
CTCF ChIP-seq signal.


<p align="center">
  <img src="image/CTCF_binding_prediction_HepG2_GM12878.png" width="900" alt="Cross-cell-type prediction">
</p>

<p align="center">
  <em>Figure 2. CTCF binding prediction in HepG2 and GM12878 cells.</em>
</p>

### ISM evaluation

<p align="center">
  <img src="image/CTCF_ISM.png" width="900" alt="ISM">
</p>

<p align="center">
  <em>Figure 3. In silico mutagenesis.</em>
</p>

## Tests and build

```bash
python -m unittest discover -s tests
python -m pip install build
bash build.sh
```

For development, use `python -m pip install -e .` from the repository root. Reinstall after changing command-line entry points in `setup.py`.

## License

CTCFseek is released under the [MIT License](LICENSE).
