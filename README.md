# CTCFseek

CTCFseek predicts CTCF binding probabilities and CTCF ChIP-seq signal using genomic DNA, ATAC-seq accessibility and an embedded trainable CTCF motif scanner. The included checkpoint was trained on K562 (hg38).

## Installation

Python 3.12+ is required. Install a PyTorch build appropriate for your CPU or GPU if necessary.

```bash
git clone https://github.com/BenxiaHu/CTCFseek.git
cd CTCFseek
python -m pip install .
CTCFseek --help
CTCFseek --version
```

The pretrained checkpoint is provided in `models/` in the repository. Keep its path available when running predictions. CPU and CUDA are supported; CUDA is selected automatically when available.

## Input data

- Reference genome: FASTA, with chromosome names matching the ATAC bigWig. pyfaidx can generate a FASTA index.
- ATAC-seq: CPM normalization and bigWig format. ATAC-seq：BAM → 1 bp bigWig. bamCoverage -b ATAC.bam -o ATAC.cpm.bw \
    --Offset 1 --binSize 1 --normalizeUsing CPM --ignoreForNormalization chrM
- BED: headerless, tab-delimited, zero-based half-open chromosome/start/end, optionally a region ID. Use valid reference coordinates.
- Model: `models/CTCFseek_dna_atac_motif_best_model.pt`. Motif weights are embedded; no external JASPAR file is needed at inference.

## Predict selected regions

```bash
CTCFseek --model models/CTCFseek_dna_atac_motif_best_model.pt \
  --input examples/example_regions.bed --fasta /path/hg38.fa \
  --atac /path/sample.atac.cpm.bw --output predictions.tsv
```

Output columns: chrom, start, end, peakid, probability (maximum bin probability), prediction (thresholded region call), n_sites, site_positions (zero-based summit coordinates), max_pred_cpm. Bins overlapping region boundaries are included. 

Example coordinates are illustrative, not validated binding sites.

## Predict chromosome-wide tracks

```bash
CTCFseek --model models/CTCFseek_dna_atac_motif_best_model.pt \
  --chroms chr1,chr8,chr21 --fasta /path/hg38.fa \
  --atac /path/sample.atac.cpm.bw --output results --batch-size 16
```

Use `--chroms all` for chr1–22 and chrX, or `--chroms test` for chr1, chr8, chr21. 
Outputs are `pred_ctcf_cpm_10bp.bw` and `pred_ctcf_sites.narrowPeak`. 
The bigWig omits zero intervals and merges adjacent equal values after rounding to two decimals. 
The narrowPeak signalValue contains maximum predicted probability; pValue and qValue are unavailable (-1). 
These are predictions, not experimental peak calls. 
Whole-chromosome inference may require substantial RAM and GPU memory; reduce batch size for GPU memory constraints.

## CLI options

`--model` and `--output` are required; 
choose exactly one of `--input` and `--chroms`. 
`--fasta` and `--atac` are required for genomic inference with the supplied checkpoint. 
`--threshold` overrides the checkpoint threshold (~0.578448); 
`--batch-size` defaults to 64. 
`-V` prints the version. Sequence-only TSV (ID and sequence, no header) requires a separately trained no-ATAC model, which is not included.

## Model architecture and performance


## Model architecture

CTCFseek integrates genomic DNA sequences, ATAC-seq 
accessibility signals, and an embedded trainable CTCF 
motif scanner to predict CTCF binding probabilities 
and ChIP-seq signal at 10-bp resolution.

<p align="center">
  <img src="image/model.png" width="800" alt="CTCFseek model architecture">
</p>

<p align="center">
  <em>Figure 1. Deep learning architecture of CTCFseek.</em>
</p>

## Model performance

The model was trained on K562 cells and evaluated 
on held-out chromosomes (chr1, chr8, and chr21).

| Metric | Performance |
|--------|------------:|
| AUPRC | 0.811 |
| Pearson's r | 0.836 |

### Cross-cell-type evaluation

<p align="center">
  <img src="image/CTCF_binding_prediction_HepG2_GM12878.png" width="900" alt="Cross-cell-type prediction">
</p>

<p align="center">
  <em>Figure 2. CTCF binding prediction in HepG2 and GM12878 cells.</em>
</p>


## Tests and build

```bash
python -m unittest discover -s tests
python -m pip install build
bash build.sh
```

