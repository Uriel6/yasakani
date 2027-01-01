#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert Qwen4 PEFT LoRA weights into the YASAKANI startup LoRA format."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
from pathlib import Path

import numpy as np

BASE_MODEL = 'Qwen/Qwen4-35B-A3B'
NUM_LAYERS = 40
MODULES = ('q_proj', 'k_proj', 'v_proj', 'o_proj')
OUTPUTS = {'q_proj': 8192, 'k_proj': 512, 'v_proj': 512, 'o_proj': 2048}
KEY = re.compile(r'base_model\.model\.model\.(?:language_model\.)?layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.lora_([AB])\.weight\Z')


def _unique(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError('duplicate key in the safetensors header')
    return out


def _read_tensors(path):
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError('invalid safetensors header')
    length, = struct.unpack_from('<Q', raw)
    if length > len(raw) - 8:
        raise ValueError('invalid safetensors header length')
    header = json.loads(raw[8:8 + length], object_pairs_hook=_unique)
    if not isinstance(header, dict):
        raise ValueError('invalid safetensors header')
    data = memoryview(raw)[8 + length:]
    tensors = {}
    ranges = []
    for name, info in header.items():
        if name == '__metadata__':
            if not isinstance(info, dict) or any(not isinstance(x, str) for x in info.values()):
                raise ValueError('invalid safetensors metadata: expected strings')
            continue
        if not isinstance(info, dict):
            raise ValueError(f'invalid tensor descriptor: {name}')
        dtype = info.get('dtype')
        if dtype not in ('F32', 'F16', 'BF16'):
            raise ValueError(f'unsupported dtype {dtype} for {name}')
        shape = info.get('shape')
        offsets = info.get('data_offsets')
        if (not isinstance(shape, list) or any(type(x) is not int or x < 0 for x in shape)
                or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(x) is not int for x in offsets)):
            raise ValueError(f'invalid shape or offsets for {name}')
        start, end = offsets
        size = 4 if dtype == 'F32' else 2
        if start < 0 or end < start or end > len(data) or end - start != math.prod(shape) * size:
            raise ValueError(f'invalid data offsets or shape for {name}')
        ranges.append((start, end))
        a = np.frombuffer(data[start:end], dtype={'F32': '<f4', 'F16': '<f2', 'BF16': '<u2'}[dtype]).reshape(shape)
        if dtype == 'BF16':
            a = (a.astype('<u4') << 16).view('<f4')
        tensors[name] = a
    previous = 0
    for start, end in sorted(ranges):
        if start != previous:
            raise ValueError('overlapping or non-contiguous tensor offsets')
        previous = end
    if previous != len(data):
        raise ValueError('unreferenced safetensors data')
    return tensors


def _write_tensors(path, tensors, metadata):
    header = {'__metadata__': metadata}
    payload = []
    offset = 0
    for name, tensor in tensors.items():
        with np.errstate(over='ignore', invalid='ignore'):
            a = np.asarray(tensor, dtype='<f2', order='C')
        if not np.isfinite(a).all():
            raise ValueError(f'{name} has values that are not finite in FP16')
        raw = a.tobytes()
        header[name] = {'dtype': 'F16', 'shape': list(a.shape), 'data_offsets': [offset, offset + len(raw)]}
        offset += len(raw)
        payload.append(raw)
    encoded = json.dumps(header, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    encoded += b' ' * (-len(encoded) % 8)
    # Write next to the output and rename: a failure keeps the previous file.
    path = Path(path).resolve()
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    # Opened outside the try: a file that was already there is not ours to delete.
    f = open(temporary, 'xb')
    try:
        with f:
            f.write(struct.pack('<Q', len(encoded)))
            f.write(encoded)
            for raw in payload:
                f.write(raw)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def convert(config_path, tensor_path, output_path, *, source=None, source_revision=None):
    """Convert explicit PEFT config and tensor paths; raise ValueError on invalid input."""
    config_path, tensor_path, output_path = map(Path, (config_path, tensor_path, output_path))
    config = json.loads(config_path.read_text(encoding='utf-8'))
    if not isinstance(config, dict):
        raise ValueError('adapter config must be an object')
    if config.get('peft_type', 'LORA') != 'LORA':
        raise ValueError(f"unsupported peft_type {config['peft_type']}: expected LORA")
    # PEFT often stores the local directory of the base model, on either kind of path.
    base = config.get('base_model_name_or_path')
    name = BASE_MODEL.rsplit('/', 1)[1]
    if not isinstance(base, str) or re.split(r'[/\\]', base.rstrip('/\\'))[-1] != name:
        raise ValueError(f'unsupported base_model_name_or_path {base!r}: '
                         f'expected {BASE_MODEL} or a path ending in {name}')
    targets = config.get('target_modules')
    if not isinstance(targets, list) or not targets or any(x not in MODULES for x in targets):
        raise ValueError('unsupported target_modules: only q_proj, k_proj, v_proj, o_proj are supported')
    for field in ('use_dora', 'rank_pattern', 'alpha_pattern', 'modules_to_save', 'lora_bias',
                  'alora_invocation_tokens', 'layer_replication', 'target_parameters',
                  'trainable_token_indices', 'use_qalora', 'use_bdlora', 'arrow_config',
                  'astra_config', 'kasa_config', 'monteclora_config', 'velora_config',
                  'megatron_config'):
        if config.get(field):
            raise ValueError(f'unsupported {field}')
    init = config.get('init_lora_weights', True)
    if isinstance(init, str) and (init in ('olora', 'corda', 'loftq', 'lora_ga')
                                  or init == 'pissa' or init.startswith('pissa_niter_')):
        raise ValueError(f'unsupported init_lora_weights {init}: the adapter is relative to a '
                         'modified base; re-save it with PEFT path_initial_model_for_weight_conversion')
    if config.get('bias', 'none') != 'none':
        raise ValueError('unsupported bias: expected none')
    rank = config.get('r')
    if type(rank) is not int or rank <= 0:
        raise ValueError('rank must be a positive integer')
    alpha = config.get('lora_alpha')
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha):
        raise ValueError('lora_alpha must be finite')
    rslora = config.get('use_rslora', False)
    if not isinstance(rslora, bool):
        raise ValueError('use_rslora must be boolean')
    grouped = {}
    for key, array in _read_tensors(tensor_path).items():
        match = KEY.fullmatch(key)
        if not match:
            raise ValueError(f'unsupported target tensor: {key}')
        layer, module, part = match.groups()
        layer = int(layer)
        if layer >= NUM_LAYERS:
            raise ValueError(f'layer {layer} is out of range in {key}: '
                             f'{name} has layers 0 to {NUM_LAYERS - 1}')
        if module not in targets:
            raise ValueError(f'target tensor {key} is not in target_modules')
        if array.ndim != 2:
            raise ValueError(f'invalid shape for {key}: {array.shape}')
        rank_dim = array.shape[0 if part == 'A' else 1]
        if rank_dim != rank:
            raise ValueError(f'inconsistent rank for {key}: expected {rank}, got {rank_dim}')
        shape = (rank, 4096 if module == 'o_proj' else 2048) if part == 'A' else (OUTPUTS[module], rank)
        if array.shape != shape:
            raise ValueError(f'invalid shape for {key}: expected {shape}, got {array.shape}')
        pair = grouped.setdefault(layer, {}).setdefault(module, {})
        if part in pair:
            raise ValueError(f'duplicate target tensor for layer {layer} {module} {part}')
        pair[part] = array
    if not grouped:
        raise ValueError('adapter contains no target tensors')
    output = {}
    for layer, modules in sorted(grouped.items()):
        for module, pair in modules.items():
            if set(pair) != {'A', 'B'}:
                raise ValueError(f'missing LoRA A or B tensor for layer {layer} {module}')
        for part in ('A', 'B'):
            blocks = []
            for module in MODULES:
                shape = (rank, 4096 if module == 'o_proj' else 2048) if part == 'A' else (OUTPUTS[module], rank)
                blocks.append(modules[module][part] if module in modules else np.zeros(shape, dtype='<f2'))
            output[f'layers.{layer}.qsa_qkv.lora_{part.lower()}'] = np.concatenate(blocks[:3], axis=0)
            output[f'layers.{layer}.qsa_o.lora_{part.lower()}'] = blocks[3]
    metadata = {
        'format': 'yskn-q4-lora-v1', 'base_model': base,
        'source': str(source if source is not None else config_path.parent),
        'rank': str(rank), 'lora_alpha': str(alpha),
        'scale': str(alpha / (math.sqrt(rank) if rslora else rank)),
        'use_rslora': str(rslora).lower(), 'layers': ','.join(map(str, sorted(grouped))),
        'target_modules': ','.join(module for module in MODULES if module in targets),
    }
    if source_revision is not None:
        metadata['source_revision'] = str(source_revision)
    if output_path.resolve() in (config_path.resolve(), tensor_path.resolve()):
        raise ValueError('output must not overwrite an input')
    _write_tensors(output_path, output, metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Convert a Qwen4-35B-A3B PEFT LoRA to FP16 YASAKANI safetensors. Only QSA q/k/v/o projections are supported; q/k/v are fused in row order.')
    parser.add_argument('input', nargs='+', help='adapter directory, or adapter_config.json and adapter_model.safetensors paths')
    parser.add_argument('-o', '--output', required=True, help='output safetensors path')
    parser.add_argument('--source-revision', help='source adapter revision stored in metadata')
    args = parser.parse_args(argv)
    if len(args.input) == 1:
        root = Path(args.input[0])
        config, tensors, source = root / 'adapter_config.json', root / 'adapter_model.safetensors', str(root)
    elif len(args.input) == 2:
        config, tensors = map(Path, args.input)
        source = str(config.parent)
    else:
        parser.error('provide an adapter directory or exactly two input paths')
    try:
        convert(config, tensors, args.output, source=source, source_revision=args.source_revision)
    except (ValueError, OSError, UnicodeError, TypeError, OverflowError) as exc:
        parser.exit(2, f'{parser.prog}: error: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
