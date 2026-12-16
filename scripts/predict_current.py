"""Numeric inference for the archived current six-path model; no fitting or WAV input."""
from argparse import ArgumentParser
from pathlib import Path
import json
import os

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(key, '1')

import numpy as np
from scipy.special import softmax
from predict_hole import Committee, SCHEMA, standardize_input

ROOT = Path(__file__).resolve().parents[1]


class CurrentModel:
    def __init__(self, models=None):
        models = Path(models) if models else ROOT / 'models'
        self.committee = Committee(package=models / 'five/committee_parameters.npz')
        with np.load(models / 'additional_head.npz', allow_pickle=False) as z:
            self.parameters = {key: z[key] for key in z.files}
        if not np.array_equal(self.parameters['classes'], [0, 1, 2]):
            raise ValueError('Expected archived ordinal class order [0, 1, 2].')

    def predict(self, features):
        expected = set(SCHEMA) | {'manual384'}
        if set(features) != expected:
            raise ValueError(f'Expected acoustic keys {sorted(expected)}.')
        x = standardize_input({key: features[key] for key in SCHEMA})
        manual = np.asarray(features['manual384'], dtype=np.float64)
        if manual.shape == (384,):
            manual = manual[None, :]
        if manual.shape != (len(x['canonical_manual']), 384) or not np.isfinite(manual).all():
            raise ValueError('manual384 must contain finite values with shape (N, 384).')
        p = self.parameters
        old = self.committee.predict(x)['probabilities']
        raw = np.column_stack((manual, x['canonical_manual'][:, 272:]))
        c = (x['canonical_dymn'] - p['cnn_mean']) / p['cnn_scale']
        c = c @ p['pca_components'].T - p['pca_mean'] @ p['pca_components'].T
        c = (c - p['pc_mean']) / p['pc_scale'] * p['cnn_multiplier']
        design = np.column_stack(((raw - p['manual_mean']) / p['manual_scale'], c))
        fresh = softmax(design @ p['coef'].T + p['intercept'], axis=1)
        alpha = float(p['alpha'])
        current = (1 - alpha) * old + alpha * fresh
        if np.any(current < 0) or not np.allclose(current.sum(axis=1), 1, atol=1e-12, rtol=0):
            raise RuntimeError('Invalid current model probabilities.')
        return {'probabilities': current, 'stage': current.argmax(axis=1)}


def load_features(path):
    with np.load(path, allow_pickle=False) as z:
        allowed = set(SCHEMA) | {'manual384', 'indices'}
        if set(z.files) - allowed:
            raise ValueError('Input file contains unsupported arrays.')
        return {key: z[key] for key in allowed - {'indices'}}, z['indices'] if 'indices' in z else None


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--features', required=True, type=Path)
    parser.add_argument('--models', type=Path, help='Alternate numeric model directory.')
    parser.add_argument('--output', type=Path, help='Write JSON instead of printing.')
    args = parser.parse_args()
    features, indices = load_features(args.features)
    result = CurrentModel(args.models).predict(features)
    if indices is not None:
        result['indices'] = indices
    result['model'] = 'archived_current_six_path'
    result['class_order'] = [0, 1, 2]
    message = json.dumps(result, default=lambda a: a.tolist(), indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(message)
    else:
        print(message, end='')


if __name__ == '__main__':
    main()
