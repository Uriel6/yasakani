#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Public-interface tests for the CPU Qwen4 PEFT converter."""
import importlib.util
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'tools/convert/qwen4_lora_convert.py'
MODULES = ('q_proj', 'k_proj', 'v_proj', 'o_proj')
SHAPES = {'q_proj': ((4, 2048), (8192, 4)), 'k_proj': ((4, 2048), (512, 4)),
          'v_proj': ((4, 2048), (512, 4)), 'o_proj': ((4, 4096), (2048, 4))}


def save(path, arrays, dtype='F32'):
    header, payload = {}, bytearray()
    for name, a in arrays.items():
        a = np.asarray(a, dtype='<f4')
        if dtype == 'BF16':
            raw = (a.view('<u4') >> 16).astype('<u2').tobytes()
        else:
            raw = a.astype({'F32': '<f4', 'F16': '<f2'}[dtype]).tobytes()
        header[name] = {'dtype': dtype, 'shape': list(a.shape), 'data_offsets': [len(payload), len(payload) + len(raw)]}
        payload.extend(raw)
    h = json.dumps(header).encode()
    h += b' ' * (-len(h) % 8)
    path.write_bytes(struct.pack('<Q', len(h)) + h + payload)


def load(path):
    raw = path.read_bytes()
    n, = struct.unpack('<Q', raw[:8])
    header = json.loads(raw[8:8+n])
    result = {}
    for name, desc in header.items():
        if name == '__metadata__':
            continue
        assert desc['dtype'] == 'F16'
        start, end = desc['data_offsets']
        result[name] = np.frombuffer(raw[8+n+start:8+n+end], dtype='<f2').reshape(desc['shape'])
    return header['__metadata__'], result


class ConvertTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = {'base_model_name_or_path': 'Qwen/Qwen4-35B-A3B', 'r': 4,
                       'lora_alpha': 8, 'target_modules': list(MODULES), 'bias': 'none'}
        self.arrays = {}
        for layer in (3, 7):
            for i, module in enumerate(MODULES):
                if layer == 7 and module == 'k_proj':
                    continue
                for part, shape in zip(('A', 'B'), SHAPES[module]):
                    key = f'base_model.model.model.language_model.layers.{layer}.self_attn.{module}.lora_{part}.weight'
                    self.arrays[key] = np.full(shape, (layer + i / 4 + (part == 'B') / 8) / 7, dtype=np.float32)

    def write_input(self, dtype='F32'):
        (self.root / 'adapter_config.json').write_text(json.dumps(self.config))
        save(self.root / 'adapter_model.safetensors', self.arrays, dtype)

    def cli(self, *args):
        return subprocess.run([sys.executable, '-B', str(SCRIPT), *map(str, args)], capture_output=True, text=True)

    def check_output(self, out, dtype='F32', rslora=False):
        meta, got = load(out)
        self.assertEqual(meta['format'], 'yskn-q4-lora-v1')
        self.assertEqual(meta['base_model'], 'Qwen/Qwen4-35B-A3B')
        self.assertEqual(meta['source'], str(self.root))
        self.assertEqual(meta['source_revision'], 'rev')
        self.assertEqual(int(meta['rank']), 4)
        self.assertEqual(float(meta['lora_alpha']), 8)
        self.assertEqual(float(meta['scale']), 4 if rslora else 2)
        self.assertEqual(meta['use_rslora'].lower(), str(rslora).lower())
        self.assertEqual(meta['layers'], '3,7')
        self.assertEqual(set(meta['target_modules'].split(',')), set(MODULES))
        names = {f'layers.{layer}.qsa_{kind}.lora_{part}' for layer in (3, 7) for kind in ('qkv', 'o') for part in ('a', 'b')}
        self.assertEqual(set(got), names)
        for layer in (3, 7):
            for part, idx in (('A', 0), ('B', 1)):
                blocks = []
                for module in MODULES:
                    shape = SHAPES[module][idx]
                    key = next((k for k in self.arrays if f'layers.{layer}.' in k and f'.{module}.lora_{part}.' in k), None)
                    a = self.arrays[key] if key else np.zeros(shape, dtype=np.float32)
                    if dtype == 'BF16':
                        a = ((a.view('<u4') >> 16) << 16).astype('<u4').view('<f4')
                    blocks.append(a.astype('<f2'))
                np.testing.assert_array_equal(got[f'layers.{layer}.qsa_qkv.lora_{part.lower()}'], np.concatenate(blocks[:3]))
                np.testing.assert_array_equal(got[f'layers.{layer}.qsa_o.lora_{part.lower()}'], blocks[3])

    def test_cli_f32_and_module_f16_bf16_prefixes(self):
        self.write_input()
        out = self.root / 'out.safetensors'
        p = self.cli(self.root, '-o', out, '--source-revision', 'rev')
        self.assertEqual(p.returncode, 0, p.stderr)
        self.check_output(out)
        spec = importlib.util.spec_from_file_location('q4_lora', SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for dtype in ('F16', 'BF16'):
            with self.subTest(dtype=dtype):
                self.config['use_rslora'] = True
                self.arrays = {k.replace('.language_model.layers.', '.layers.'): v for k, v in self.arrays.items()}
                self.write_input(dtype)
                mod.convert(self.root / 'adapter_config.json', self.root / 'adapter_model.safetensors', out,
                            source=str(self.root), source_revision='rev')
                self.check_output(out, dtype=dtype, rslora=True)
        p = self.cli(self.root / 'adapter_config.json', self.root / 'adapter_model.safetensors', '-o', out, '--source-revision', 'rev')
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_help(self):
        p = self.cli('--help')
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn('safetensors', p.stdout)
        self.assertIn('q/k/v/o', p.stdout)
        self.assertEqual(p.stderr, '')

    def test_rejects_token_triggered_lora(self):
        self.config['alora_invocation_tokens'] = [123, 456]
        self.write_input()
        out = self.root / 'alora.safetensors'
        p = self.cli(self.root, '-o', out)
        self.assertEqual((p.returncode, p.stdout, p.stderr), (
            2, '', 'qwen4_lora_convert.py: error: unsupported alora_invocation_tokens\n',
        ))
        self.assertFalse(out.exists())

    def test_rejects_unrepresentable_options(self):
        cases = {
            'alora_invocation_tokens': [123], 'layer_replication': [[0, 1]],
            'target_parameters': ['weight'], 'trainable_token_indices': [123],
            'use_qalora': True, 'use_bdlora': True,
            **{field: {'enabled': True} for field in (
                'arrow_config', 'astra_config', 'kasa_config', 'monteclora_config',
                'velora_config', 'megatron_config')},
        }
        for field, value in cases.items():
            with self.subTest(field=field):
                self.config[field] = value
                self.write_input()
                out = self.root / f'{field}.safetensors'
                p = self.cli(self.root, '-o', out)
                self.assertEqual((p.returncode, p.stdout, p.stderr),
                                 (2, '', f'qwen4_lora_convert.py: error: unsupported {field}\n'))
                self.assertFalse(out.exists())
                sentinel = b'pre-existing adapter must survive rejection'
                out.write_bytes(sentinel)
                p = self.cli(self.root / 'adapter_config.json',
                             self.root / 'adapter_model.safetensors', '-o', out)
                self.assertEqual((p.returncode, p.stdout, p.stderr),
                                 (2, '', f'qwen4_lora_convert.py: error: unsupported {field}\n'))
                self.assertEqual(out.read_bytes(), sentinel)
                del self.config[field]

    def test_rejects_residual_base_initializations(self):
        # PiSSA, OLoRA, CorDA, LoftQ and LoRA-GA adapters are relative to a modified base
        # unless PEFT re-saved them with path_initial_model_for_weight_conversion, which
        # writes init_lora_weights=True.
        for value in ('pissa', 'pissa_niter_16', 'olora', 'corda', 'loftq', 'lora_ga'):
            with self.subTest(init_lora_weights=value):
                self.config['init_lora_weights'] = value
                self.write_input()
                out = self.root / f'{value}.safetensors'
                p = self.cli(self.root, '-o', out)
                self.assertEqual((p.returncode, p.stdout), (2, ''))
                self.assertEqual(p.stderr, (
                    f'qwen4_lora_convert.py: error: unsupported init_lora_weights {value}: '
                    'the adapter is relative to a modified base; re-save it with PEFT '
                    'path_initial_model_for_weight_conversion\n'))
                self.assertFalse(out.exists())

    def test_init_only_options_convert(self):
        # CorDA, EVA, LoRA-GA and LoftQ only choose initial weights; inference is plain LoRA.
        self.config.update({
            'corda_config': {'method': 'ipm'}, 'eva_config': {'rho': 2.0},
            'lora_ga_config': {'bsz': 2}, 'loftq_config': {'loftq_bits': 4},
            'init_lora_weights': 'eva',
        })
        self.write_input()
        out = self.root / 'init-only.safetensors'
        p = self.cli(self.root, '-o', out, '--source-revision', 'rev')
        self.assertEqual((p.returncode, p.stdout, p.stderr), (0, '', ''))
        self.check_output(out)

    def test_pi_shaped_defaults_convert(self):
        self.config.update({
            'alora_invocation_tokens': None, 'layer_replication': None,
            'target_parameters': None, 'trainable_token_indices': None,
            'use_qalora': False, 'use_bdlora': None,
            **{field: None for field in (
                'arrow_config', 'astra_config', 'corda_config', 'eva_config',
                'kasa_config', 'lora_ga_config', 'monteclora_config',
                'velora_config', 'megatron_config')},
            'loftq_config': {}, 'init_lora_weights': True, 'qalora_group_size': 16,
            'megatron_core': 'megatron.core', 'revision': None,
            'layers_to_transform': None, 'layers_pattern': None,
            'rank_pattern': {}, 'alpha_pattern': {},
        })
        self.write_input()
        out = self.root / 'defaults.safetensors'
        p = self.cli(self.root, '-o', out, '--source-revision', 'rev')
        self.assertEqual((p.returncode, p.stdout, p.stderr), (0, '', ''))
        self.check_output(out)

    def test_rejections(self):
        cases = [
            ('target_modules', ['q_proj', 'in_proj_qkv'], 'target'),
            ('target_modules', ['in_proj_z'], 'target'),
            ('target_modules', ['out_proj'], 'target'),
            ('target_modules', ['experts'], 'target'),
            ('target_modules', ['lm_head'], 'target'),
            ('use_dora', True, 'dora'), ('rank_pattern', {'q_proj': 2}, 'rank_pattern'),
            ('alpha_pattern', {'q_proj': 2}, 'alpha_pattern'), ('modules_to_save', ['lm_head'], 'modules_to_save'),
            ('lora_bias', True, 'bias'), ('bias', 'all', 'bias'),
            ('r', 8, 'rank'),
        ]
        for key, value, message in cases:
            with self.subTest(key=key):
                original = self.config.get(key)
                self.config[key] = value
                self.write_input()
                out = self.root / f'{key}.safetensors'
                p = self.cli(self.root, '-o', out)
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn(message, p.stderr.lower())
                self.assertFalse(out.exists())
                if original is None:
                    del self.config[key]
                else:
                    self.config[key] = original
        key = next(iter(self.arrays))
        original = self.arrays[key]
        for value, message in [(original[:, :-1], 'shape'), (original[:-1], 'rank')]:
            with self.subTest(message=message):
                self.arrays[key] = value
                self.write_input()
                out = self.root / f'bad_{message}.safetensors'
                p = self.cli(self.root, '-o', out)
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn(message, p.stderr.lower())
                self.assertFalse(out.exists())
        self.arrays[key] = original
        self.arrays['base_model.model.model.layers.3.self_attn.in_proj_z.lora_A.weight'] = original
        self.write_input()
        out = self.root / 'unsupported.safetensors'
        p = self.cli(self.root, '-o', out)
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn('target', p.stderr.lower())
        self.assertFalse(out.exists())

    def refused(self, out, message):
        """The CLI refuses the input and leaves what was at ``out``."""
        out.write_bytes(b'keep')
        p = self.cli(self.root, '-o', out)
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn(message, p.stderr)
        self.assertEqual(out.read_bytes(), b'keep')

    def refused_without_output(self, name, message):
        """The CLI exits 2 with exactly ``message`` and creates or changes no file."""
        out = self.root / name
        expected = (2, '', f'qwen4_lora_convert.py: error: {message}\n')
        files = sorted(self.root.iterdir())
        p = self.cli(self.root, '-o', out)
        self.assertEqual((p.returncode, p.stdout, p.stderr), expected)
        self.assertEqual(sorted(self.root.iterdir()), files)
        out.write_bytes(b'keep')
        p = self.cli(self.root, '-o', out)
        self.assertEqual((p.returncode, p.stdout, p.stderr), expected)
        self.assertEqual(out.read_bytes(), b'keep')
        self.assertEqual(sorted(self.root.iterdir()), sorted([*files, out]))

    def refused_base(self, name, received):
        self.write_input()
        self.refused_without_output(name, (
            f'unsupported base_model_name_or_path {received}: '
            'expected Qwen/Qwen4-35B-A3B or a path ending in Qwen4-35B-A3B'))

    def rename_layer(self, old, new):
        self.arrays = {k.replace(f'.layers.{old}.', f'.layers.{new}.'): v for k, v in self.arrays.items()}

    def test_missing_base_model_is_refused(self):
        del self.config['base_model_name_or_path']
        self.refused_base('absent', 'None')
        for name, value, received in (('null', None, 'None'), ('empty', '', "''")):
            with self.subTest(value=value):
                self.config['base_model_name_or_path'] = value
                self.refused_base(name, received)

    def test_foreign_base_model_is_refused(self):
        cases = ('Qwen/Qwen3.8-27B', 'Qwen/Qwen4-35B-A3B-Instruct', '/models/Qwen4-35B-A3B/checkpoint-100',
                 '/models/my-Qwen4-35B-A3B', 'qwen/qwen4-35b-a3b', 35)
        for i, value in enumerate(cases):
            with self.subTest(value=value):
                self.config['base_model_name_or_path'] = value
                self.refused_base(f'foreign{i}', repr(value))

    def test_local_base_model_directory_is_accepted(self):
        cases = ('/data/models/Qwen4-35B-A3B', '/data/models/Qwen4-35B-A3B/', '../Qwen4-35B-A3B',
                 'Qwen4-35B-A3B', 'C:\\models\\Qwen4-35B-A3B')
        for i, value in enumerate(cases):
            with self.subTest(value=value):
                self.config['base_model_name_or_path'] = value
                self.write_input()
                out = self.root / f'local{i}'
                p = self.cli(self.root, '-o', out)
                self.assertEqual((p.returncode, p.stdout, p.stderr), (0, '', ''))
                self.assertEqual(load(out)[0]['base_model'], value)

    def test_last_layer_converts(self):
        self.rename_layer(7, 39)
        self.write_input()
        out = self.root / 'out'
        p = self.cli(self.root, '-o', out)
        self.assertEqual((p.returncode, p.stdout, p.stderr), (0, '', ''))
        meta, got = load(out)
        self.assertEqual(meta['layers'], '3,39')
        self.assertIn('layers.39.qsa_qkv.lora_a', got)

    def test_layer_out_of_range_is_refused(self):
        self.rename_layer(7, 40)
        self.write_input()
        key = next(k for k in self.arrays if '.layers.40.' in k)
        self.refused_without_output(
            'out', f'layer 40 is out of range in {key}: Qwen4-35B-A3B has layers 0 to 39')

    def test_existing_temporary_file_is_kept(self):
        # The temporary name carries the converter's process id, so the file is made in that process.
        self.write_input()
        out = self.root.resolve() / 'out'
        out.write_bytes(b'keep')
        code = ('import os, pathlib, runpy, sys; out = pathlib.Path(sys.argv[-1]); '
                'temporary = out.with_name(f".{out.name}.{os.getpid()}.tmp"); '
                'temporary.write_bytes(b"theirs"); print(temporary); sys.argv = sys.argv[1:]; '
                'runpy.run_path(sys.argv[0], run_name="__main__")')
        p = subprocess.run([sys.executable, '-B', '-c', code, str(SCRIPT), str(self.root), '-o', str(out)],
                           capture_output=True, text=True)
        temporary = Path(p.stdout.removesuffix('\n'))
        self.assertEqual((p.returncode, p.stderr), (
            2, f"qwen4_lora_convert.py: error: [Errno 17] File exists: '{temporary}'\n"))
        self.assertEqual(temporary.read_bytes(), b'theirs')
        self.assertEqual(out.read_bytes(), b'keep')

    def test_values_outside_fp16_are_refused(self):
        key = next(iter(self.arrays))
        for value in (70000, float('nan'), float('inf')):
            with self.subTest(value=value):
                self.arrays[key].flat[0] = value
                self.write_input()
                self.refused(self.root / 'out', 'not finite in FP16')
        self.arrays[key].flat[0] = 65504
        self.write_input()
        self.assertEqual(self.cli(self.root, '-o', self.root / 'max').returncode, 0)

    def test_malformed_header_is_refused(self):
        self.write_input()
        path = self.root / 'adapter_model.safetensors'
        raw = path.read_bytes()
        n, = struct.unpack_from('<Q', raw)
        for prefix, message in ((json.dumps(next(iter(self.arrays))) + ':{},', 'duplicate key'),
                                ('"__metadata__":{"x":1},', 'invalid safetensors metadata')):
            with self.subTest(message=message):
                header = b'{' + prefix.encode() + raw[9:8 + n]
                path.write_bytes(struct.pack('<Q', len(header)) + header + raw[8 + n:])
                self.refused(self.root / 'out', message)

    def test_other_peft_types_are_refused(self):
        self.config['peft_type'] = 'ADALORA'
        self.write_input()
        self.refused(self.root / 'out', 'unsupported peft_type')
        self.config['peft_type'] = 'LORA'
        self.write_input()
        self.assertEqual(self.cli(self.root, '-o', self.root / 'lora').returncode, 0)

    def test_output_hard_linked_to_the_input_keeps_the_input(self):
        self.write_input()
        path = self.root / 'adapter_model.safetensors'
        before = path.read_bytes()
        out = self.root / 'out'
        out.hardlink_to(path)
        self.assertEqual(self.cli(self.root, '-o', out).returncode, 0)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(load(out)[0]['format'], 'yskn-q4-lora-v1')

    @unittest.skipIf(sys.platform == 'win32', 'needs RLIMIT_FSIZE')
    def test_failed_write_keeps_the_previous_output(self):
        self.write_input()
        out = self.root / 'out'
        out.write_bytes(b'keep')
        files = sorted(p.name for p in self.root.iterdir())
        code = ('import resource, runpy, signal, sys; signal.signal(signal.SIGXFSZ, signal.SIG_IGN); '
                'resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096)); sys.argv = sys.argv[1:]; '
                'runpy.run_path(sys.argv[0], run_name="__main__")')
        p = subprocess.run([sys.executable, '-B', '-c', code, str(SCRIPT), str(self.root), '-o', str(out)],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertEqual(out.read_bytes(), b'keep')
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), files)


if __name__ == '__main__':
    unittest.main()
