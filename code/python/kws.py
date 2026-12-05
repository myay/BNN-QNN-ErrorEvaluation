"""Keyword spotting on Google Speech Commands v2 (12 classes, MLPerf Tiny / "Hello Edge" setup).

Classes: the 10 keywords yes, no, up, down, left, right, on, off, stop, go, plus "_silence_" and "_unknown_"
(the other 25 words). Splits: the official validation_list.txt / testing_list.txt; everything else is training data.
As in the TensorFlow speech-commands example (used by Hello Edge and MLPerf Tiny), silence and unknown each make up
10 % of a split (relative to the number of keyword clips): unknown clips are drawn at random from the other words,
silence clips are 1 s segments of the background-noise recordings (scaled by a random volume in [0, 1]); the draw
is fixed (seed 0), so every run uses the same clips. Training augmentation: random time shift of up to +-100 ms
and, with probability 0.8, background noise with a volume in [0, 0.1]. Test clips are not augmented.

Features: 10 MFCCs from 40 mel bands, 30 ms windows, 20 ms hop, no centering -> 49 x 10 per 1 s clip, then
standardized with the mean / std of the training clips (one value per MFCC coefficient). Input: 1 x 49 x 10.

Data: <data_dir>/SpeechCommands/speech_commands_v0.02/ (the extracted speech_commands_v0.02.tar.gz of
http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz, 2.4 GB; downloaded on first use). On first use
the selected clips are decoded once and cached as int16 tensors in <data_dir>/SpeechCommands/kws12_<split>.pt.
WAV files are read with Python's wave module; torchaudio is only used for the MFCC transform (pure PyTorch).
"""
from __future__ import print_function

import glob
import os
import random
import tarfile
import urllib.request
import wave

import numpy as np
import torch

URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
KEYWORDS = ("yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go")
CLASSES = ("_silence_", "_unknown_") + KEYWORDS
SR = 16000
SILENCE_PCT = UNKNOWN_PCT = 10.0


def _load(path):
    try:
        return torch.load(path, weights_only=False)     # our own cache files (tensors and lists)
    except TypeError:                                    # PyTorch < 1.13
        return torch.load(path)


def _root(data_dir):
    return os.path.join(data_dir, "SpeechCommands", "speech_commands_v0.02")


def download(data_dir):
    root = _root(data_dir)
    if os.path.isfile(os.path.join(root, "testing_list.txt")):
        return root
    os.makedirs(root, exist_ok=True)
    tgz = os.path.join(os.path.dirname(root), "speech_commands_v0.02.tar.gz")
    print("Downloading Speech Commands v2 (2.4 GB) to", tgz)
    urllib.request.urlretrieve(URL, tgz)
    with tarfile.open(tgz) as t:
        t.extractall(root)
    os.remove(tgz)
    return root


def read_wav(path):
    with wave.open(path, "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return x


def _pad(x):
    return np.pad(x, (0, max(0, SR - len(x))))[:SR]


def _noise(root):
    return [read_wav(f) for f in sorted(glob.glob(os.path.join(root, "_background_noise_", "*.wav")))]


def _select(root, split, seed=0):
    """[(relative path or None for silence, label)] of a split, with 10 % silence and 10 % unknown"""
    lists = {s: set(open(os.path.join(root, s + "_list.txt")).read().split())
             for s in ("validation", "testing")}
    files = sorted(os.path.relpath(f, root) for f in glob.glob(os.path.join(root, "*", "*.wav"))
                   if not f.split(os.sep)[-2].startswith("_"))
    if split == "train":
        files = [f for f in files if f not in lists["validation"] and f not in lists["testing"]]
    else:
        files = [f for f in files if f in lists[split]]
    known = [(f, CLASSES.index(f.split("/")[0])) for f in files if f.split("/")[0] in KEYWORDS]
    unknown = [f for f in files if f.split("/")[0] not in KEYWORDS]
    rng = random.Random(seed)
    rng.shuffle(unknown)
    n_unk = int(round(len(known) * UNKNOWN_PCT / 100))
    n_sil = int(round(len(known) * SILENCE_PCT / 100))
    return known + [(f, 1) for f in unknown[:n_unk]] + [(None, 0)] * n_sil


def _cache(data_dir, split):
    path = os.path.join(data_dir, "SpeechCommands", "kws12_{}.pt".format(split))
    if os.path.isfile(path):
        return _load(path)
    root = download(data_dir)
    sel = _select(root, split)
    noise = _noise(root)
    rng = np.random.RandomState({"train": 0, "validation": 1, "testing": 2}[split])
    x = np.zeros((len(sel), SR), dtype=np.int16)
    for i, (f, _) in enumerate(sel):
        if f is None:
            n = noise[rng.randint(len(noise))]
            s = rng.randint(len(n) - SR)
            x[i] = (n[s:s + SR] * rng.uniform(0, 1)).astype(np.int16)
        else:
            x[i] = _pad(read_wav(os.path.join(root, f)))
    data = {"x": torch.from_numpy(x), "y": torch.tensor([y for _, y in sel])}
    if split == "train":
        data["noise"] = [torch.from_numpy(n.copy()) for n in noise]
    torch.save(data, path)
    print("Cached {} clips of the {} split in {}".format(len(sel), split, path))
    return data


class MFCC(object):
    def __init__(self):
        import torchaudio
        self.t = torchaudio.transforms.MFCC(sample_rate=SR, n_mfcc=10, log_mels=True,
                                            melkwargs={"n_fft": 480, "win_length": 480, "hop_length": 320,
                                                       "n_mels": 40, "center": False, "f_min": 20, "f_max": 4000})

    def __call__(self, wav):                      # (16000,) float -> (49, 10)
        return self.t(wav).transpose(-1, -2)


class SpeechCommandsKWS(torch.utils.data.Dataset):
    """12-class keyword spotting; items are (1 x 49 x 10 standardized MFCCs, label)."""

    def __init__(self, data_dir, split="train", train=None, stats=None):
        self.split = split
        self.train = split == "train" if train is None else train
        d = _cache(data_dir, split)
        self.x, self.y = d["x"], d["y"]
        self.targets = self.y.tolist()
        self.classes = list(CLASSES)
        self.noise = d.get("noise") or _cache(data_dir, "train")["noise"]
        self.mfcc = MFCC()
        if stats is None:
            stats = self._stats(data_dir)
        self.mean, self.std = stats

    def _stats(self, data_dir):
        path = os.path.join(data_dir, "SpeechCommands", "kws12_mfcc_stats.pt")
        if os.path.isfile(path):
            return _load(path)
        x = _cache(data_dir, "train")["x"]
        f = torch.stack([self.mfcc(x[i].float() / 32768) for i in range(0, len(x), 10)])
        stats = (f.mean((0, 1)), f.std((0, 1)))
        torch.save(stats, path)
        return stats

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        w = self.x[i].float() / 32768
        if self.train:
            s = random.randint(-1600, 1600)                       # time shift up to +-100 ms
            w = torch.roll(w, s)
            if s > 0:
                w[:s] = 0
            elif s < 0:
                w[s:] = 0
            if random.random() < 0.8:
                n = self.noise[random.randrange(len(self.noise))]
                o = random.randint(0, len(n) - SR)
                w = torch.clamp(w + random.uniform(0, 0.1) * n[o:o + SR].float() / 32768, -1, 1)
        f = (self.mfcc(w) - self.mean) / self.std
        return f.unsqueeze(0), int(self.y[i])


def get_kws_datasets(data_dir):
    train = SpeechCommandsKWS(data_dir, "train")
    test = SpeechCommandsKWS(data_dir, "testing", stats=(train.mean, train.std))
    return train, test
