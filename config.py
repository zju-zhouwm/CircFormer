from dataclasses import dataclass
from itertools import product

import torch

KMER_SIZE = 6
MAIN_BP = 512
FLANK_BP = 50
PAD_ID = 0
UNK_ID = 1
DNA_VOCAB = {'[PAD]': PAD_ID, '[UNKNOW]': UNK_ID}
DNA_VOCAB.update({''.join(bases): index for index, bases in enumerate(product('ACGT', repeat=KMER_SIZE), 2)})


@dataclass(frozen=True)
class Config:
    embedding_dim: int = 256
    hidden_dim: int = 512
    num_head: int = 4
    attn_dim: int = 0
    cnn_channels: int = 64
    ffn_dim: int = 2048
    global_layers: int = 2
    window_layers: int = 1
    local_feature_dim: int = 64
    position_dim: int = 64
    dropout: float = 0.2


def resolve_device(device=None):
    target = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if target.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use --device cpu or install CUDA-enabled PyTorch.')
    return target
