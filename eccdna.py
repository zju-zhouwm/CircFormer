import argparse
import json
import logging
from pathlib import Path

from checkpoint import checkpoint_path
from config import resolve_device
from predictor import predict_csv, score_dataset
from preprocess import TripletDataset
from trainer import classification_metrics, train


def main():
    parser = argparse.ArgumentParser(description='Train or run CircFormer.')
    parser.add_argument('-t', '--task', required=True, choices=['train', 'test', 'predict', 'candidates', 'pipe'])
    parser.add_argument('-i', '--input', required=True, help='CSV for model tasks, BAM for candidates/pipe')
    parser.add_argument('-o', '--output', help='Training/candidate directory or predictions file')
    parser.add_argument('-m', '--model-path', '--model_path', help='Checkpoint file or training directory')
    parser.add_argument('-r', '--reference', help='Reference FASTA for candidates/pipe')
    parser.add_argument('--cluster-eps', '--cluster_eps', type=int, default=200)
    parser.add_argument('-e', '--epochs', type=int, default=10)
    parser.add_argument('-b', '--batch-size', '--batch_size', type=int, default=4)
    parser.add_argument('-l', '--lr', type=float, default=3e-4)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--validation-ratio', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=61)
    parser.add_argument('--split-seed', type=int, default=61)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--report', help='Optional test metrics JSON')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')

    if args.task in ('test', 'predict', 'pipe') and not args.model_path:
        parser.error(f'{args.task} requires -m MODEL')
    if args.task in ('predict', 'candidates', 'pipe') and not args.output:
        parser.error(f'{args.task} requires -o OUTPUT')
    if args.task in ('candidates', 'pipe') and not args.reference:
        parser.error(f'{args.task} requires -r REFERENCE')
    if not 0 <= args.threshold <= 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error('Invalid threshold, batch size or worker count')

    source = Path(args.input)
    try:
        if args.task == 'train':
            if source.is_dir():
                source /= 'train.csv'
            train(source, args.output or 'results', resolve_device(args.device), args.epochs, args.batch_size,
                  args.lr, args.num_workers, args.validation_ratio, args.seed, args.split_seed)
        elif args.task == 'test':
            if source.is_dir():
                source /= 'test.csv'
            report = Path(args.report) if args.report else None
            if report and report.resolve() in {source.resolve(), checkpoint_path(args.model_path).resolve()}:
                raise ValueError('Report must differ from the input and checkpoint')
            dataset = TripletDataset(source)
            probabilities, labels = score_dataset(args.model_path, dataset, args.batch_size, args.device, args.num_workers)
            metrics = classification_metrics(labels, probabilities[:, 1], args.threshold)
            report_text = json.dumps(metrics, indent=2, allow_nan=False)
            print(report_text)
            if report:
                report.parent.mkdir(parents=True, exist_ok=True)
                report.write_text(report_text + '\n', encoding='utf-8')
        elif args.task == 'predict':
            count = predict_csv(args.model_path, source, args.output, args.batch_size, args.device,
                                args.num_workers, args.threshold)
            print(f'Predicted {count} rows to {args.output}')
        else:
            from genomic_pipeline import run_candidates

            model = args.model_path if args.task == 'pipe' else None
            count = run_candidates(source, args.reference, args.output, args.cluster_eps,
                                   model, args.batch_size, args.device, args.num_workers, args.threshold)
            print(f'Saved {count} candidates to {args.output}')
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
