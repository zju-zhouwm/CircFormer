from dataclasses import asdict, fields
import hashlib
import json
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile

import torch

from config import Config, DNA_VOCAB, FLANK_BP, KMER_SIZE, MAIN_BP, resolve_device
from model import CircFormer


def save_checkpoint(path, model, config, epoch, metrics):
    payload = {'config': asdict(config), 'model_state_dict': model.state_dict(),
               'epoch': epoch, 'metrics': metrics}
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        torch.save(payload, staging)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def checkpoint_path(path):
    path = Path(path)
    return path / 'model.pth' if path.is_dir() else path


def _read_config_with_encoding(payload):
    settings = payload['config']
    expected = {
        'architecture': 'circformer', 'model_variant': 'full', 'fusion_mode': 'interaction',
        'local_mode': 'flank_cross', 'local_encoding': 'onehot', 'global_position_encoding': 'symmetric',
        'flank_position_encoding': 'sinusoidal', 'k': KMER_SIZE, 'step': 1, 'max_input_bp': MAIN_BP,
        'context_bp': FLANK_BP, 'min_main_bp': FLANK_BP, 'rope_base': 10000.0,
        'use_lstm': False, 'conditional_global': False, 'rc_average': False,
        'cross_attention': False, 'cross_attn_arm': 0, 'triplet_weight': 0,
    }
    vocab_hash = hashlib.sha256(json.dumps(DNA_VOCAB, sort_keys=True).encode()).hexdigest()
    config_fields = {field.name for field in fields(Config)}
    encoding = payload['encoding']
    if (not config_fields.issubset(settings)
            or any(settings.get(name) != value for name, value in expected.items())
            or payload.get('prediction_head') != 'fusion'
            or not isinstance(encoding, dict) or encoding.get('vocab_sha256') != vocab_hash):
        raise ValueError('Checkpoint input encoding or architecture is incompatible with CircFormer')
    return {name: settings[name] for name in config_fields}


def load_model(path, device=None):
    path = checkpoint_path(path)
    device = resolve_device(device)
    try:
        payload = torch.load(path, map_location='cpu', weights_only=True)
    except (pickle.UnpicklingError, EOFError) as error:
        raise ValueError(f'Invalid model checkpoint: {path}') from error
    if (not isinstance(payload, dict) or not isinstance(payload.get('config'), dict)
            or not isinstance(payload.get('model_state_dict'), dict)):
        raise ValueError('Expected a CircFormer checkpoint with model weights and configuration')
    settings = payload['config']
    weights = payload['model_state_dict']
    if 'encoding' in payload:
        settings = _read_config_with_encoding(payload)
        # Pooling the single global window is an identity.
        unused = {'window_pool.score.weight', 'window_pool.score.bias'}
        weights = {name: value for name, value in weights.items() if name not in unused}
    try:
        model = CircFormer(Config(**settings))
    except TypeError as error:
        raise ValueError('Checkpoint configuration is incompatible with CircFormer') from error
    model.load_state_dict(weights)
    return model.to(device).eval(), device
