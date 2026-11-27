import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from checkpoint import checkpoint_path
from predictor import score_dataset
from preprocess import TripletDataset


def main():
    parser = argparse.ArgumentParser(description='Export ROC points for a labeled test CSV.')
    parser.add_argument('-m', '--model', required=True)
    parser.add_argument('-i', '--input', required=True)
    parser.add_argument('-o', '--output', required=True)
    parser.add_argument('-b', '--batch-size', '--batch_size', type=int, default=4)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    args = parser.parse_args()
    try:
        output = Path(args.output)
        report = output.with_suffix('.metrics.json')
        protected = {Path(args.input).resolve(), checkpoint_path(args.model).resolve()}
        if output.resolve() == report.resolve() or protected.intersection((output.resolve(), report.resolve())):
            raise ValueError('ROC outputs must be distinct from each other and from the inputs')
        dataset = TripletDataset(args.input)
        if set(dataset.labels) != {0, 1}:
            raise ValueError('ROC requires both classes')
        probabilities, labels = score_dataset(args.model, dataset, args.batch_size, args.device)
        positive = probabilities[:, 1]
        fpr, tpr, thresholds = roc_curve(labels, positive)
        output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({'fpr': fpr, 'tpr': tpr, 'thresholds': thresholds}).to_csv(output, index=False)
        auc = roc_auc_score(labels, positive)
        report.write_text(json.dumps({'auc': auc, 'sample_count': len(labels)}, indent=2), encoding='utf-8')
        print(f'ROC AUC={auc:.4f}')
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
