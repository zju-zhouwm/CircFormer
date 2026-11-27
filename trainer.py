import csv
import logging
from pathlib import Path
import random

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score)
from torch.nn import functional as F
from torch.utils.data import Subset

from checkpoint import save_checkpoint
from config import Config
from model import CircFormer
from predictor import predict_probabilities
from preprocess import TrainingSubset, TripletDataset, make_loader, move_inputs


def classification_metrics(labels, probabilities, threshold=0.5):
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold must be between 0 and 1')
    predictions = probabilities > threshold
    both_classes = len(np.unique(labels)) == 2
    return {
        'accuracy': accuracy_score(labels, predictions),
        'precision': precision_score(labels, predictions, zero_division=0),
        'recall': recall_score(labels, predictions, zero_division=0),
        'f1': f1_score(labels, predictions, zero_division=0),
        'mcc': matthews_corrcoef(labels, predictions),
        'roc_auc': roc_auc_score(labels, probabilities) if both_classes else None,
        'average_precision': average_precision_score(labels, probabilities) if both_classes else None,
        'confusion_matrix': confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        'sample_count': len(labels),
        'threshold': threshold,
    }


def train(source, output, device, epochs=10, batch_size=4, lr=3e-4, num_workers=0,
          validation_ratio=0.2, seed=61, split_seed=61):
    if epochs < 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError('Training needs positive epochs and learning rate')
    output = Path(output)
    checkpoint, log = output / 'model.pth', output / 'train_log.csv'
    if Path(source).resolve() in {checkpoint.resolve(), log.resolve()}:
        raise ValueError('Training outputs must differ from the input CSV')
    dataset = TripletDataset(source)
    train_indices, val_indices = dataset.split(validation_ratio, split_seed)
    train_loader = make_loader(TrainingSubset(dataset, train_indices), batch_size, num_workers,
                               device, training=True, seed=seed)
    val_loader = make_loader(Subset(dataset, val_indices), batch_size, num_workers, device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    config = Config()
    model = CircFormer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    logger = logging.getLogger(__name__)
    output.mkdir(parents=True, exist_ok=True)
    best_ap, meaningful_ap, stale, best_epoch = -float('inf'), -float('inf'), 0, 0

    with log.open('w', encoding='utf-8', newline='') as handle:
        names = ['accuracy', 'precision', 'recall', 'f1', 'mcc', 'roc_auc', 'average_precision']
        writer = csv.DictWriter(handle, ['epoch', 'train_loss', *names], extrasaction='ignore')
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            for inputs, labels in train_loader:
                labels = labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(*move_inputs(inputs, device), return_heads=True)
                loss = (F.cross_entropy(logits['fusion'], labels)
                        + 0.3 * F.cross_entropy(logits['global'], labels)
                        + 0.5 * F.cross_entropy(logits['local'], labels))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                total_loss += loss.detach().item() * len(labels)

            probabilities, labels = predict_probabilities(model, val_loader, device)
            metrics = classification_metrics(labels, probabilities[:, 1])
            train_loss = total_loss / len(train_indices)
            writer.writerow(dict(metrics, epoch=epoch, train_loss=train_loss))
            handle.flush()
            ap = metrics['average_precision']
            if ap > best_ap:
                save_checkpoint(checkpoint, model, config, epoch, metrics)
                best_ap, best_epoch = ap, epoch
            if ap > meaningful_ap + 0.001:
                meaningful_ap, stale = ap, 0
            else:
                stale += 1
            logger.info('Epoch %d/%d loss=%.4f val_accuracy=%.4f val_ap=%.4f',
                        epoch, epochs, train_loss, metrics['accuracy'], ap)
            if stale >= 5:
                break
    logger.info('Saved %s (epoch %d, val_ap=%.4f)', checkpoint, best_epoch, best_ap)
    return checkpoint
