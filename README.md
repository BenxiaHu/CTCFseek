
# Silencerseek

Silencerseek is a deep learning-based framework for predicting candidate transcriptional silencers from DNA sequences. Silencerseek employs a convolutional neural network with residual blocks (CNN-ResNet) to learn sequence features associated with silencer activity and distinguish candidate silencers from non-silencer sequences.

Silencerseek provides a pretrained model and a user-friendly command-line interface for sequence-based silencer prediction.

## 1. Installation

### Requirements

- Python >= 3.9
- PyTorch >= 2.0
- NumPy >= 1.21
- Pandas >= 1.5

### Install Silencerseek

Clone the GitHub repository and install Silencerseek:

```bash
git clone https://github.com/BenxiaHu/Silencerseek.git

cd Silencerseek

python -m pip install .
```

Alternatively, install Silencerseek in editable mode:

```bash
python -m pip install -e .
```

Check the installation:

```bash
Silencerseek --help
```

Check the version:

```bash
Silencerseek --version
```

Both `Silencerseek` and `silencerseek` can be used as command-line commands.

## 2. Input data

Silencerseek requires a tab-separated text file (TSV) containing two columns without a header:

- Column 1: Sequence ID
- Column 2: DNA sequence

For example:

```text
peak_1	ACGTACGTA.....CGTACGTACGT
peak_2	TGCATGCAT.....GCATGCATGCA
peak_3	ATGCGTACG.....TAGCTAGCTAG
```

The input DNA sequences are automatically:

- Converted to uppercase.
- Padded with N at the end if shorter than 200 bp.
- Truncated to the first 200 bp if longer than 200 bp.
- Converted into five-channel one-hot encoded arrays.

The five input channels represent A, C, G, T, and N. Other nucleotide characters are encoded as N.

For optimal consistency with the pretrained model, 200-bp DNA sequences are recommended.

An example input file is available at:

```text
examples/example_sequences.tsv
```

## 3. Predict candidate silencers

Silencerseek predicts candidate silencers using the pretrained CNN-ResNet model.

### Basic usage

```bash
Silencerseek \
    --model models/SilencerSeek_best_model.pth \
    --input examples/example_sequences.tsv \
    --output predictions.tsv
```

### Predict user-provided sequences

```bash
Silencerseek \
    --model models/SilencerSeek_best_model.pth \
    --input candidate_sequences.tsv \
    --output silencer_predictions.tsv
```

Silencerseek automatically uses a CUDA-enabled GPU when available. Otherwise, predictions are performed on the CPU.

The pretrained model is provided in the `models/` directory of the GitHub repository.

## 4. Command-line options

```text
usage: Silencerseek [-h] --model MODEL
                         --input INPUT
                         --output OUTPUT
                         [-V]
```

| Argument | Description | Required |
| --- | --- | --- |
| `--model` | Path to the pretrained PyTorch model (.pth) | Yes |
| `--input` | Path to the input TSV file containing DNA sequences | Yes |
| `--output` | Path to the output prediction file | Yes |
| `-h`, `--help` | Show help information and exit | No |
| `-V`, `--version` | Show the software version and exit | No |

## 5. Output format

Silencerseek generates a tab-separated output file containing four columns:

| Column | Description |
| --- | --- |
| peakid | Input sequence ID |
| fasta | Original DNA sequence converted to uppercase |
| probability | Sigmoid-transformed silencer prediction score |
| prediction | Binary silencer classification (0 or 1) |

The prediction score ranges from 0 to 1.

A classification threshold of 0.3786 is used:

- 1: Predicted silencer (score >= 0.3786).
- 0: Predicted non-silencer (score < 0.3786).

Higher prediction scores indicate a stronger model-predicted likelihood of being a silencer. These scores are not necessarily calibrated probabilities or quantitative measurements of silencer activity.

An example prediction file is available at:

```text
examples/example_predictions.tsv
```

The example sequences are provided for software demonstration and are not experimentally validated silencers.

## 6. Model architecture

Silencerseek uses a convolutional neural network with residual connections (CNN-ResNet) to extract sequence features associated with transcriptional silencers.

The model takes a 200-bp DNA sequence as input. Each sequence is converted into a five-channel one-hot encoded matrix representing A, C, G, T, and N.

The encoded sequences are processed through an initial convolutional layer, max-pooling, three residual blocks, and fully connected layers. The final output is transformed into a prediction score using a sigmoid function.

<p align="center">
  <img src="image/model.png" alt="Silencerseek model architecture" width="90%">
</p>

<p align="center">
  <strong>Figure 1. Deep learning architecture of Silencerseek.</strong>
</p>


## 7. Pretrained model

The pretrained Silencerseek model is available in the `models/` directory:

```text
models/SilencerSeek_best_model.pth
```

The model checkpoint contains the trained PyTorch model parameters and can be loaded using the model architecture defined in:

```text
Silencerseek/model.py
```

The sequence preprocessing, model loading, prediction, and command-line interface are implemented in:

```text
Silencerseek/predict.py
```

The pretrained model can be used for prediction without additional model training.

## 8. Model performance

Silencerseek is designed to distinguish candidate silencers from non-silencer sequences.

Model performance can be evaluated using the following classification metrics:

- Area under the receiver operating characteristic curve (AUROC)
- Area under the precision-recall curve (AUPRC)
- Accuracy
- Precision
- Recall
- F1-score
- Matthews correlation coefficient (MCC)

Verified model performance results and independent validation datasets will be documented when available.

Computational predictions should be interpreted as candidate silencer prioritization rather than experimental confirmation of silencer activity.

## 9. Repository structure

```text
Silencerseek/
├── Silencerseek/
│   ├── __init__.py
│   ├── _version.py
│   ├── model.py
│   └── predict.py
├── models/
│   └── SilencerSeek_best_model.pth
├── examples/
│   ├── example_regions.bed
├── image/
│   └── model.png
├── README.md
├── LICENSE
├── setup.py
├── pyproject.toml
├── requirements.txt
└── build.sh
```

## 10. Build the package

Install the Python build package:

```bash
python -m pip install build
```

Build Silencerseek:

```bash
bash build.sh
```

Alternatively:

```bash
python -m build
```

The generated distribution files will be available in the `dist/` directory.

The pretrained model checkpoint is distributed through the GitHub repository and is not automatically included in the Python wheel.

