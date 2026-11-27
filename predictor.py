from pathlib import Path

import numpy as np
import pandas as pd
import torch

from checkpoint import checkpoint_path, load_model
from preprocess import TripletDataset, make_loader, move_inputs


@torch.inference_mode()
def predict_probabilities(model, loader, device):
    probabilities, labels = [], []
    model.eval()
    for inputs, batch_labels in loader:
        logits = model(*move_inputs(inputs, device))
        probabilities.append(logits.softmax(-1).cpu().numpy())
        labels.append(batch_labels.numpy())
    probabilities = np.concatenate(probabilities)
    if not np.isfinite(probabilities).all():
        raise RuntimeError('Nonfinite prediction probabilities')
    return probabilities, np.concatenate(labels)


def score_dataset(model_path, dataset, batch_size=4, device=None, num_workers=0):
    model, device = load_model(model_path, device)
    loader = make_loader(dataset, batch_size, num_workers, device)
    return predict_probabilities(model, loader, device)


def prediction_frame(probabilities, threshold):
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold must be between 0 and 1')
    return pd.DataFrame({'row_index': np.arange(len(probabilities)),
                         'prediction': (probabilities[:, 1] > threshold).astype(int),
                         'prob_0': probabilities[:, 0], 'prob_1': probabilities[:, 1]})


def predict_csv(model_path, input_csv, output_csv, batch_size=4, device=None, num_workers=0, threshold=0.5):
    output = Path(output_csv)
    if output.resolve() in {Path(input_csv).resolve(), checkpoint_path(model_path).resolve()}:
        raise ValueError('Prediction output must differ from the input and checkpoint')
    dataset = TripletDataset(input_csv, require_labels=False)
    probabilities, _ = score_dataset(model_path, dataset, batch_size, device, num_workers)
    rows = prediction_frame(probabilities, threshold)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output, index=False, sep='\t' if output.suffix.lower() == '.tsv' else ',')
    return len(rows)
