"""Offline model preparation; the application itself uses Java only."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['OMP_NUM_THREADS'] = '4'
import gzip
import json
import struct
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import affine_transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/mnist'
MODEL = ROOT / 'src/main/resources/model'
rng = np.random.default_rng(20261203)

def labels(name):
    return np.frombuffer(gzip.decompress((DATA / name).read_bytes()), np.uint8, offset=8).copy()

def forward(x, weights):
    w1, b1, w2, b2 = weights
    h = np.maximum(0, x @ w1 + b1)
    z = h @ w2 + b2
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return h, p

def accuracy(x, y, weights):
    predictions = np.concatenate([forward(x[s:s+512], weights)[1].argmax(1)
                                  for s in range(0, len(x), 512)])
    return float((predictions == y).mean()), predictions

def save(weights):
    w1, b1, w2, b2 = weights
    with (MODEL / 'mnist-mlp.bin').open('wb') as out:
        out.write(struct.pack('>5i', 0x444e4554, 1, 784, len(b1), 10))
        for a in (w1.T, b1, w2.T, b2):
            out.write(a.astype('>f8').tobytes())

def augment(images):
    result = images.copy().reshape(-1, 28, 28)
    for i in range(len(result)):
        if rng.random() < 0.6:
            angle = rng.uniform(-0.15, 0.15)
            scale = rng.uniform(0.9, 1.1)
            shear = rng.uniform(-0.12, 0.12)
            matrix = np.array([[np.cos(angle), -np.sin(angle) + shear],
                               [np.sin(angle), np.cos(angle)]]) / scale
            offset = np.array([13.5, 13.5]) - matrix @ np.array([13.5, 13.5]) + rng.uniform(-1, 1, 2)
            result[i] = affine_transform(result[i], matrix, offset, order=1, mode='constant', prefilter=False)
    return result.reshape(-1, 784)

def write(path, x, y, indices):
    with gzip.open(path, 'wb') as out:
        out.write(struct.pack('>i', len(indices)))
        for i in indices:
            out.write(bytes([int(y[i])]))
            out.write(x[i].astype('>f4').tobytes())


def main():
    x = np.fromfile(DATA / 'train.f32', '>f4').astype(np.float32).reshape(-1, 784)
    y = labels('train-labels-idx1-ubyte.gz')
    xt = np.fromfile(DATA / 'fixed-test.f32', '>f4').astype(np.float32).reshape(-1, 784)
    yt = labels('t10k-labels-idx1-ubyte.gz')
    ids = rng.permutation(len(x))
    train, valid = ids[:55000], ids[55000:]
    hidden = 128
    weights = [(rng.normal(size=(784, hidden)) * np.sqrt(2/784)).astype(np.float32),
               np.zeros(hidden, np.float32),
               (rng.normal(size=(hidden, 10)) * np.sqrt(2/hidden)).astype(np.float32),
               np.zeros(10, np.float32)]
    velocities = [np.zeros_like(w) for w in weights]
    best_accuracy = 0
    history = []
    for epoch in range(1, 31):
        started = time.monotonic()
        ids = rng.permutation(train)
        aug = augment(x[ids])
        rate = 0.04 if epoch <= 15 else 0.015 if epoch <= 24 else 0.005
        for start in range(0, len(ids), 128):
            batch = aug[start:start+128]
            targets = y[ids[start:start+128]]
            w1, b1, w2, b2 = weights
            h, p = forward(batch, weights)
            delta = p.copy()
            delta[np.arange(len(batch)), targets] -= 1
            delta /= len(batch)
            dh = (delta @ w2.T) * (h > 0)
            gradients = [batch.T @ dh + 0.0001*w1, dh.sum(0), h.T @ delta + 0.0001*w2, delta.sum(0)]
            for w, v, g in zip(weights, velocities, gradients):
                v *= 0.9
                v -= rate * g
                w += v
        val, _ = accuracy(x[valid], y[valid], weights)
        if val > best_accuracy:
            best_accuracy = val
            best = [w.copy() for w in weights]
            save(best)
        history.append({'epoch': epoch, 'validation_accuracy': val})
        print(f'Epoch {epoch}: validation {val:.4%}, {time.monotonic()-started:.1f}s', flush=True)
    final, predictions = accuracy(xt, yt, best)
    report = {'improved_end_to_end_accuracy': final,
              'validation_accuracy': best_accuracy, 'training_count': 55000, 'validation_count': 5000,
              'test_count': 10000, 'seed': 20261203, 'history': history,
              'per_class_accuracy': {str(c):float((predictions[yt==c] == c).mean()) for c in range(10)}}
    (ROOT / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    replay = [int(i) for label in range(10) for i in train[y[train] == label][:60]]
    write(MODEL / 'replay.bin.gz', x, y, replay)
    fixture = [int(i) for label in range(10) for i in np.flatnonzero(yt == label)[:100]]
    write(ROOT / 'src/test/resources/quality-samples.bin.gz', xt, yt, fixture)
    raw = np.frombuffer(gzip.decompress((DATA / 't10k-images-idx3-ubyte.gz').read_bytes()), np.uint8, offset=16).reshape(-1, 784)
    with gzip.open(MODEL / 'mnist-examples.bin.gz', 'wb') as out:
        out.write(struct.pack('>i', len(fixture)))
        for i in fixture:
            out.write(bytes([int(yt[i])]))
            out.write(raw[i].tobytes())
    print(json.dumps(report, indent=2), flush=True)

if __name__ == '__main__':
    main()
