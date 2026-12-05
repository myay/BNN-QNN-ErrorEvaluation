"""Smoke test of the installation and of every model in the zoo (about 1-2 minutes on one GPU).

Checks, in this order:
  1. kernels   the compiled CUDA kernels flip bits at the requested rate (binary, 4 bit and 8 bit)
  2. models    every registry entry (model x type) on random inputs of its default dataset's geometry:
               - one training step: finite loss and gradients; Clippy clips the conv / linear weights to [-1, 1]
               - eval forward: output shape (batch, classes), finite, identical when repeated without errors
               - bit errors: set_error_rate reaches every quantized layer, p = 0.3 changes the output, and
                 reset_error_rate restores the clean output
  3. accuracy  short training of BNN vgg3 and 4-bit QNN vgg3 on FashionMNIST (a few hundred batches, downloads
               FashionMNIST once, ~30 MB): clean test accuracy is reasonable and drops strongly at p = 0.3
  4. datasets  (only with --datasets) one real test batch of every model's default dataset; datasets that are not
               on disk are skipped (no downloads)
  5. lm        (only with --lm) Qwen3-0.6B: one forward pass without and with bit errors (downloads ~1.2 GB once)

python3 scripts/smoke_test.py                          # kernels, all models, accuracy check
python3 scripts/smoke_test.py --only vgg3,dscnn        # a subset of the models
python3 scripts/smoke_test.py --no-accuracy            # no data needed at all
python3 scripts/smoke_test.py --datasets --data-dir data

Exit code 0 if no check failed (skipped checks do not count as failures), 1 otherwise.
"""
from __future__ import print_function

import argparse
import os
import sys
import time
import traceback

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code", "python"))

RESULTS = []          # (section, name, status, detail)


class Skip(Exception):
    pass


def check(section, name, fn):
    t0 = time.time()
    try:
        detail = fn() or ""
        status = "PASS"
    except Skip as e:
        status, detail = "SKIP", str(e)
    except Exception as e:      # noqa: B902 (report every failure, keep going)
        status = "FAIL"
        detail = "{}: {}".format(type(e).__name__, e)
        if VERBOSE:
            traceback.print_exc()
    detail = "{} ({:.1f}s)".format(detail, time.time() - t0).strip()
    RESULTS.append((section, name, status, detail))
    print("{:<5} {:<9} {:<28} {}".format(status, section, name, detail), flush=True)


def expect(cond, msg):
    if not cond:
        raise AssertionError(msg)


# --------------------------------------------------------------------------
# 1. kernels
# --------------------------------------------------------------------------
def kernel_binary(p=0.1, n=1000000):
    from QuantMethods import make_binary_methods
    from QuantizedNN import apply_error_model
    _, em = make_binary_methods(p)
    w = torch.randint(0, 2, (1000, n // 1000), device="cuda").float() * 2 - 1
    out = apply_error_model(w, em)
    expect(set(out.unique().tolist()) <= {-1.0, 1.0}, "output is not in {-1, +1}")
    rate = (out != w).float().mean().item()
    expect(abs(rate - p) < 0.1 * p, "flip rate {:.4f}, expected {}".format(rate, p))
    em.resetErrorModel()
    expect(torch.equal(apply_error_model(w, em), w), "p = 0 changes the weights")
    return "flip rate {:.4f} at p = {}".format(rate, p)


def kernel_quantized(bits, p=0.1, rows=1000, cols=1000):
    from QuantMethods import make_quantized_methods
    from QuantizedNN import apply_error_model
    _, em = make_quantized_methods(bits, p)
    top = 2 ** bits - 1
    codes = torch.randint(0, top + 1, (rows, cols), device="cuda").float()
    codes[0, 0], codes[0, 1] = 0, top            # the error model encodes with the tensor's min / max
    out = apply_error_model(codes, em) + 2 ** (bits - 1)    # returns signed codes
    expect(torch.equal(out, out.round()) and out.min() >= 0 and out.max() <= top, "codes out of range")
    diff = out.long() ^ codes.long()
    flips = sum(((diff >> b) & 1).sum().item() for b in range(bits))
    rate = flips / float(codes.numel() * bits)
    expect(abs(rate - p) < 0.1 * p, "bit flip rate {:.4f}, expected {}".format(rate, p))
    return "bit flip rate {:.4f} at p = {}".format(rate, p)


# --------------------------------------------------------------------------
# 2. models
# --------------------------------------------------------------------------
def quantized_layers(model):
    from TrainTest import QUANTIZED_LAYERS
    return [m for m in model.modules() if isinstance(m, QUANTIZED_LAYERS) and m.error_model is not None]


def make_optimizer(spec, model, lr=1e-3):
    from Utils import Clippy
    if spec.optimizer == "clippy":
        return Clippy(model.parameters(), lr=lr)
    if spec.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=spec.weight_decay)
    return torch.optim.Adam(model.parameters(), lr=lr)


def build(name, kind):
    from models import get_model, get_spec
    from Datasets import dataset_geometry
    spec = get_spec(name, kind)
    c, s, n = dataset_geometry(spec.default_dataset)
    extra = {"pretrained": False} if "pretrained" in spec.model_kwargs else {}
    try:
        model = get_model(name, kind, num_classes=n, in_channels=c, input_size=s, **extra).cuda()
    except ImportError as e:
        raise Skip("missing package: {}".format(e))
    return spec, model, (c, s, n)


def input_batch(c, s, dataset, b):
    shape = (b, c, s, 10) if dataset == "SPEECHCOMMANDS" else (b, c, s, s)     # MFCCs: 49 x 10
    return torch.randn(*shape, device="cuda")


def model_check(name, kind):
    from TrainTest import set_error_rate, reset_error_rate
    from Utils import set_layer_mode
    torch.manual_seed(0)
    spec, model, (c, s, n) = build(name, kind)
    b = 2 if s >= 224 else 8
    x = input_batch(c, s, spec.default_dataset, b)
    y = torch.randint(0, n, (b,), device="cuda")
    params = sum(p.numel() for p in model.parameters())
    layers = quantized_layers(model)
    expect(layers, "no quantized layer with an error model")

    # one training step
    model.train()
    set_layer_mode(model, "train")
    opt = make_optimizer(spec, model)
    out = model(x)
    expect(tuple(out.shape) == (b, n), "training output shape {}, expected {}".format(tuple(out.shape), (b, n)))
    loss = F.cross_entropy(out, y)
    expect(torch.isfinite(loss), "training loss is {}".format(loss.item()))
    opt.zero_grad()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    expect(grads, "no parameter received a gradient")
    expect(all(torch.isfinite(g).all() for g in grads), "non-finite gradients")
    expect(any(g.abs().sum() > 0 for g in grads), "all gradients are zero")
    big = None
    if spec.optimizer == "clippy":
        big = next(p for p in model.parameters() if p.dim() > 1)
        with torch.no_grad():
            big.view(-1)[0] = 5.0
    opt.step()
    if big is not None:
        m = max(p.abs().max().item() for p in model.parameters() if p.dim() > 1)
        expect(m <= 1.0 + 1e-6, "Clippy did not clip the weights to [-1, 1] (max |w| = {:.3f})".format(m))

    # eval forward without and with bit errors
    model.eval()
    set_layer_mode(model, "eval")
    with torch.no_grad():
        reset_error_rate(model)
        clean = model(x)
        expect(tuple(clean.shape) == (b, n), "output shape {}, expected {}".format(tuple(clean.shape), (b, n)))
        expect(torch.isfinite(clean).all(), "non-finite outputs")
        expect(torch.allclose(model(x), clean, rtol=1e-4, atol=1e-4), "repeated clean forward passes differ")
        set_error_rate(model, 0.3)
        missed = sum(1 for m in layers if m.error_model.p != 0.3)
        expect(missed == 0, "set_error_rate did not reach {} of {} quantized layers".format(missed, len(layers)))
        noisy = model(x)
        rel = ((noisy - clean).norm() / clean.norm().clamp_min(1e-12)).item()
        expect(torch.isfinite(noisy).all(), "non-finite outputs at p = 0.3")
        expect(rel > 1e-3, "bit errors at p = 0.3 do not change the output (relative change {:.1e})".format(rel))
        reset_error_rate(model)
        expect(torch.allclose(model(x), clean, rtol=1e-4, atol=1e-4), "reset_error_rate does not restore the output")
    del model, opt
    torch.cuda.empty_cache()
    return "{:.2f} M params, {} faulty layers, output change at p = 0.3: {:.0%}".format(params / 1e6, len(layers),
                                                                                       rel)


# --------------------------------------------------------------------------
# 3. accuracy on FashionMNIST
# --------------------------------------------------------------------------
def accuracy_check(kind, data_dir, batches, min_clean, min_drop):
    from Datasets import get_datasets, random_subset
    from TrainTest import test, test_error
    from Utils import set_layer_mode
    torch.manual_seed(0)
    spec, model, _ = build("vgg3", kind)
    try:
        train_set, test_set = get_datasets("FMNIST", data_dir)
    except Exception as e:
        raise Skip("FashionMNIST not available in {} ({})".format(data_dir, e))
    test_set = random_subset(test_set, 2000, seed=1)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=128, shuffle=True, num_workers=1)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=500, num_workers=1)
    opt = make_optimizer(spec, model)
    model.train()
    set_layer_mode(model, "train")
    for i, (x, y) in enumerate(train_loader):
        if i == batches:
            break
        opt.zero_grad()
        F.cross_entropy(model(x.cuda()), y.cuda()).backward()
        opt.step()

    class CE(object):
        @staticmethod
        def applyCriterion(out, y):
            return F.cross_entropy(out, y, reduction="none")

    clean = test(model, CE, "cuda", test_loader, verbosity=None)
    noisy = test_error(model, CE, "cuda", test_loader, 0.3, verbosity=None)
    expect(clean >= min_clean, "clean accuracy {:.1f} % < {} % after {} batches".format(clean, min_clean, batches))
    expect(noisy <= clean - min_drop, "accuracy at p = 0.3 is {:.1f} %, clean {:.1f} %: errors have (almost) no "
                                      "effect".format(noisy, clean))
    return "clean {:.1f} %, p = 0.3: {:.1f} % ({} training batches)".format(clean, noisy, batches)


# --------------------------------------------------------------------------
# 4. real datasets (optional)
# --------------------------------------------------------------------------
def dataset_check(name, kind, data_dir):
    from Datasets import get_datasets
    spec, model, (c, s, n) = build(name, kind)
    ds = spec.default_dataset
    if ds == "SPEECHCOMMANDS" and not os.path.isfile(os.path.join(data_dir, "SpeechCommands", "kws12_testing.pt")) \
            and not os.path.isfile(os.path.join(data_dir, "SpeechCommands", "speech_commands_v0.02",
                                                "testing_list.txt")):
        raise Skip("Speech Commands not in {} (downloaded by the first training run, 2.4 GB)".format(data_dir))
    try:
        _, test_set = get_datasets(ds, data_dir, download=False)
    except ImportError as e:
        raise Skip("missing package: {}".format(e))
    except (IOError, OSError, RuntimeError) as e:
        raise Skip("{} not available: {}".format(ds, str(e).splitlines()[0]))
    x, y = next(iter(torch.utils.data.DataLoader(test_set, batch_size=4, shuffle=True)))
    expect(int(y.max()) < n, "label {} >= number of classes {}".format(int(y.max()), n))
    model.eval()
    with torch.no_grad():
        out = model(x.cuda())
    expect(tuple(out.shape) == (x.shape[0], n), "output shape {}".format(tuple(out.shape)))
    return "{}: {} test samples, input {}".format(ds, len(test_set), tuple(x.shape[1:]))


# --------------------------------------------------------------------------
# 5. language model (optional)
# --------------------------------------------------------------------------
def lm_check():
    try:
        import llm
        model = llm.QNN_Qwen3(bits=8)
    except ImportError as e:
        raise Skip("missing package: {}".format(e))
    ids = model.tokenizer("The quick brown fox jumps over the lazy dog. " * 8, return_tensors="pt").input_ids.cuda()
    with torch.no_grad():
        model.reset_error_rate()
        clean = model(ids, labels=ids).loss.item()
        model.set_error_rate(1e-2)
        noisy = model(ids, labels=ids).loss.item()
        model.reset_error_rate()
    expect(clean == clean and clean < 10, "clean loss {}".format(clean))
    expect(noisy > clean, "bit errors at p = 1e-2 do not increase the loss ({:.3f} vs {:.3f})".format(noisy, clean))
    return "loss clean {:.3f}, p = 1e-2: {:.3f}".format(clean, noisy)


def main():
    global VERBOSE
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default=None, help="comma-separated model names (default: all)")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index (default: 0)")
    ap.add_argument("--data-dir", default="data", help="dataset root (default: data, as run_master.py)")
    ap.add_argument("--no-accuracy", action="store_true", help="skip the FashionMNIST accuracy check")
    ap.add_argument("--batches", type=int, default=300, help="training batches of the accuracy check")
    ap.add_argument("--datasets", action="store_true", help="also run one real test batch per default dataset")
    ap.add_argument("--lm", action="store_true", help="also check Qwen3-0.6B (downloads ~1.2 GB once)")
    ap.add_argument("-v", "--verbose", action="store_true", help="print tracebacks of failures")
    a = ap.parse_args()
    VERBOSE = a.verbose

    if not torch.cuda.is_available():
        sys.exit("CUDA is required (the kernels only run on GPU)")
    torch.cuda.set_device(a.gpu)
    try:
        import QuantMethods  # noqa: F401
    except ImportError as e:
        sys.exit("The CUDA kernels are not installed ({}); see README.md, Installation.".format(e))
    import models
    combos = [(m, k) for m, k in models.valid_combinations() if models.get_spec(m, k).task != "lm"]
    if a.only:
        wanted = set(a.only.lower().split(","))
        unknown = wanted - set(m for m, _ in combos) - {"qwen3_0.6b"}
        if unknown:
            sys.exit("unknown model(s): {}".format(", ".join(sorted(unknown))))
        combos = [(m, k) for m, k in combos if m in wanted]

    t0 = time.time()
    print("torch {}, GPU {} ({})".format(torch.__version__, a.gpu, torch.cuda.get_device_name(a.gpu)))
    check("kernels", "binary", kernel_binary)
    for bits in (4, 8):
        check("kernels", "{} bit".format(bits), lambda bits=bits: kernel_quantized(bits))
    for m, k in combos:
        check("models", "{} {}".format(m, k), lambda m=m, k=k: model_check(m, k))
    if not a.no_accuracy and (not a.only or "vgg3" in a.only.lower().split(",")):
        check("accuracy", "vgg3 binary", lambda: accuracy_check("binary", a.data_dir, a.batches, 75, 20))
        check("accuracy", "vgg3 quantized (4 bit)",
              lambda: accuracy_check("quantized", a.data_dir, a.batches, 75, 20))
    if a.datasets:
        for m, k in combos:
            check("datasets", "{} {}".format(m, k), lambda m=m, k=k: dataset_check(m, k, a.data_dir))
    if a.lm:
        check("lm", "qwen3_0.6b 8 bit", lm_check)

    counts = {s: sum(1 for r in RESULTS if r[2] == s) for s in ("PASS", "SKIP", "FAIL")}
    print("\n{PASS} passed, {SKIP} skipped, {FAIL} failed ({t:.0f}s)".format(t=time.time() - t0, **counts))
    for sec, name, status, detail in RESULTS:
        if status == "FAIL":
            print("FAILED: {} {}: {}".format(sec, name, detail))
    sys.exit(1 if counts["FAIL"] else 0)


VERBOSE = False

if __name__ == "__main__":
    main()
