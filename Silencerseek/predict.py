import os
import argparse
import torch
import numpy as np
import pandas as pd
from .model import SilencerSeek
from ._version import __version__

def load_model(model_path, device=None):
    """
    Load the trained SilencerSeek model.
    Parameters:
    ---------
    model_path : str
        Path to the saved model .pth (state_dict).
    device : torch.device, optional
        Device to run the model on. Defaults to CUDA if available.
    Returns:
    --------
    model : torch.nn.Module
        The loaded and initialized model.
    device : torch.device
        The device on which the model is loaded.
    """
    device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SilencerSeek().to(device)
    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        print(f"Error loading the model state_dict: {e}")
        raise e
    model.eval()
    print(f"Model loaded on {device}.")
    return model, device

def pad_sequences(sequences, max_length=200, padding='post', pad_char='N'):
    """
    Pad or truncate DNA sequences to max_length.
    """
    padded = []
    for seq in sequences:
        seq = seq.upper()
        if len(seq) < max_length:
            diff = max_length - len(seq)
            seq = seq + pad_char*diff if padding=='post' else pad_char*diff + seq
        else:
            seq = seq[:max_length]
        padded.append(seq)
    return padded

def one_hot_encode(seqs, max_length=200):
    padded = pad_sequences(seqs, max_length=max_length, padding='post', pad_char='N')
    mapping = {'A':0,'C':1,'G':2,'T':3,'N':4}
    arr = np.zeros((len(padded), 5, max_length), dtype=np.float32)
    for i, seq in enumerate(padded):
        for j, nuc in enumerate(seq):
            arr[i, mapping.get(nuc,4), j] = 1.0
    return arr

def predict(model_path: str, input_path: str, output_path: str):
    """
    Read a two-column TSV (peakid, fasta), run inference, and save a TSV
    with columns: peakid, fasta, probability, prediction.
    """
    # -- load input --
    df = pd.read_csv(input_path, sep='\t', header=None, names=['peakid','fasta'])
    df['fasta'] = df['fasta'].str.upper()

    # -- load model --
    model, device = load_model(model_path)

    # -- encode & inference --
    onehot = one_hot_encode(df['fasta'], max_length=200)
    tensor = torch.tensor(onehot, device=device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.sigmoid(logits).cpu().numpy()
    preds = (probs >= 0.3786).astype(int)

    # -- assemble results --
    out = pd.DataFrame({
        'peakid':       df['peakid'],
        'fasta':        df['fasta'],
        'probability':  probs,
        'prediction':   preds
    })
    out.to_csv(output_path, sep='\t', index=False)
    print(f"Wrote predictions to {os.path.abspath(output_path)}")

def main():
    parser = argparse.ArgumentParser(
        description='Silencer Classifier: Predict silencers based on DNA sequences using a trained Silencerseek model.')
    parser.add_argument('--model', type=str, required=True, help='Path to the trained model state_dict (.pth file).')
    parser.add_argument('--input', type=str, required=True, help='Path to the input file containing DNA sequences.')
    parser.add_argument('--output', type=str, required=True, help='Path to save the prediction results.')
    parser.add_argument("-V", "--version",action="version",version="%(prog)s {}".format(__version__),help="Print version and exit")
    args = parser.parse_args()
    predict(args.model, args.input, args.output)
    print(f"Model path: {os.path.abspath(args.model)}")
    print(f"Input file path: {os.path.abspath(args.input)}")
    print(f"Output file path: {os.path.abspath(args.output)}")

if __name__ == '__main__':
    main()