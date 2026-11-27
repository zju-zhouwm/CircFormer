import argparse
from array import array
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.nn.functional import one_hot
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from config import DNA_VOCAB, FLANK_BP, KMER_SIZE, MAIN_BP, PAD_ID, UNK_ID


ALPHABET = frozenset('ACGTRYSWKMBDHVN')
COMPLEMENT = str.maketrans('ACGTRYSWKMBDHVN', 'TGCAYRSWMKVHDBN')
MASK_AMBIGUOUS = str.maketrans(dict.fromkeys(ALPHABET - set('ACGT'), 'N'))
SEQUENCE_COLUMNS = ['main', 'up', 'down']


def reverse_complement(sequence):
    return sequence.translate(COMPLEMENT)[::-1]


def normalize_sequence(sequence):
    if not isinstance(sequence, str):
        raise ValueError('DNA sequence must be a string')
    sequence = sequence.strip().upper()
    if not sequence or set(sequence) - ALPHABET:
        raise ValueError('Expected a nonempty IUPAC DNA sequence')
    return sequence


def main_view(sequence):
    if len(sequence) > MAIN_BP:
        half = MAIN_BP // 2
        return sequence[:half] + sequence[-half:]
    return sequence


def kmer_ids(sequence):
    return (DNA_VOCAB.get(sequence[start:start + KMER_SIZE], UNK_ID)
            for start in range(len(sequence) - KMER_SIZE + 1))


def encode_main(sequence):
    sequence = main_view(sequence)
    tokens = torch.tensor(list(kmer_ids(sequence)), dtype=torch.long)
    centers = torch.arange(len(tokens), dtype=torch.float32) + KMER_SIZE / 2
    return tokens, torch.minimum(centers, len(sequence) - centers)


def encode_flank(sequence):
    bases = torch.tensor(['ACGT'.find(base) for base in sequence], dtype=torch.long)
    valid = bases >= 0
    return one_hot(bases.clamp_min(0), num_classes=4).float() * valid[:, None], valid


def input_digest(main, up, down):
    tokens = array('H', kmer_ids(main_view(main))).tobytes()
    flanks = (up + down).translate(MASK_AMBIGUOUS).encode('ascii')
    return sha256(tokens + flanks).digest()


class TripletDataset(Dataset):
    def __init__(self, source, require_labels=True):
        self.frame = pd.read_csv(source, keep_default_na=False)
        required = set(SEQUENCE_COLUMNS)
        if require_labels:
            required.add('label')
        if self.frame.empty or not required.issubset(self.frame.columns):
            raise ValueError(f'Expected a nonempty CSV with columns {", ".join(sorted(required))}')

        self.records = []
        for index, row in enumerate(self.frame[SEQUENCE_COLUMNS].itertuples(index=False, name=None)):
            try:
                main, up, down = map(normalize_sequence, row)
                if len(main) < FLANK_BP or len(up) != FLANK_BP or len(down) != FLANK_BP:
                    raise ValueError(f'main requires at least {FLANK_BP} bp and each flank exactly {FLANK_BP} bp')
            except ValueError as error:
                raise ValueError(f'CSV row {index + 2}: {error}') from error
            self.records.append((main, up, down))

        if require_labels:
            labels = pd.to_numeric(self.frame['label'], errors='raise')
            if not labels.isin([0, 1]).all():
                raise ValueError('label must contain only 0 or 1')
            self.labels = labels.to_numpy(dtype=np.int64)
        else:
            self.labels = np.full(len(self.records), -1, dtype=np.int64)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.sample(index)

    def sample(self, index, augment=False):
        main, up, down = self.records[index]
        if augment and torch.rand(()).item() < 0.5:
            main, up, down = map(reverse_complement, (main, down, up))
        return encode_main(main), encode_flank(up), encode_flank(down), self.labels[index]

    def split(self, ratio, seed):
        if not 0 < ratio < 1:
            raise ValueError('Split fraction must be between 0 and 1')
        parents = list(range(len(self)))
        first_seen = {}

        def root(index):
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        # Keep both repeated full sequences and identical encoded inputs together.
        for index, (main, up, down) in enumerate(self.records):
            reverse_main, reverse_up, reverse_down = map(reverse_complement, (main, down, up))
            full_key = min(main, reverse_main)
            input_key = min(input_digest(main, up, down), input_digest(reverse_main, reverse_up, reverse_down))
            for key in (full_key, input_key):
                previous = first_seen.setdefault(key, index)
                parents[root(index)] = root(previous)

        groups = {}
        for index in range(len(self)):
            groups.setdefault(root(index), []).append(index)
        groups = list(groups.values())
        if any(len(set(self.labels[group])) != 1 for group in groups):
            raise ValueError('Repeated full sequences or equivalent model inputs have conflicting labels')
        labels = self.labels[[group[0] for group in groups]]
        if set(labels) != {0, 1} or min(np.bincount(labels)) < 2:
            raise ValueError('Splitting requires at least two independent main groups per class')

        left, right = train_test_split(np.arange(len(groups)), test_size=ratio,
                                       random_state=seed, stratify=labels)
        if set(labels[left]) != {0, 1} or set(labels[right]) != {0, 1}:
            raise ValueError('Both partitions need both classes. Adjust the split fraction or add data.')
        return (sorted(index for group in left for index in groups[group]),
                sorted(index for group in right for index in groups[group]))


class TrainingSubset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset.sample(self.indices[index], augment=True)


def collate_triplets(samples):
    main, up, down, labels = zip(*samples)
    tokens, positions = zip(*main)
    tokens = pad_sequence(tokens, batch_first=True, padding_value=PAD_ID)
    positions = pad_sequence(positions, batch_first=True)
    inputs = ((tokens, tokens != PAD_ID, positions),
              tuple(torch.stack(values) for values in zip(*up)),
              tuple(torch.stack(values) for values in zip(*down)))
    return inputs, torch.tensor(labels)


def make_loader(dataset, batch_size, num_workers, device, training=False, seed=61):
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                      shuffle=training, pin_memory=device.type == 'cuda',
                      collate_fn=collate_triplets, generator=torch.Generator().manual_seed(seed))


def move_inputs(inputs, device):
    return tuple(tuple(tensor.to(device, non_blocking=True) for tensor in branch) for branch in inputs)


def main():
    parser = argparse.ArgumentParser(description='Split labeled CSV while keeping equivalent inputs together.')
    parser.add_argument('-i', '--input', required=True)
    parser.add_argument('-o', '--output', default='data')
    parser.add_argument('--test-ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=61)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    try:
        dataset = TripletDataset(args.input)
        train_rows, test_rows = dataset.split(args.test_ratio, args.seed)
        output = Path(args.output)
        paths = (output / 'train.csv', output / 'test.csv')
        if Path(args.input).resolve() in {path.resolve() for path in paths}:
            raise ValueError('Split outputs must differ from the source CSV')
        if any(path.exists() for path in paths) and not args.overwrite:
            raise FileExistsError('Output already exists. Use --overwrite to replace it.')
        output.mkdir(parents=True, exist_ok=True)
        for path, indices in zip(paths, (train_rows, test_rows)):
            dataset.frame.iloc[indices].to_csv(path, index=False)
            print(f'{path}: {len(indices)} rows')
    except (OSError, ValueError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
