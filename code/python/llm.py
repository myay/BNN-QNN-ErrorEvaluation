"""Quantized language models with bit errors in the stored weights (used by run_master.py for models with
task "lm", e.g. --model=qwen3_0.6b).

Every nn.Linear of a pretrained Hugging Face causal LM (attention q/k/v/o, MLP gate/up/down) and the token
embedding are stored as n-bit codes with ONE quantization range per output row (per-row min/max, asymmetric
uniform): w_hat = code * step_row + min_row. The codes are produced by the framework's quantization kernel and
corrupted by its bit-flip kernel (quantizationFI.bfi_8bit through the framework's error model), with a fresh
fault pattern in every forward pass; the per-row ranges (scales) are treated as fault-free. With tied word
embeddings (Qwen3-0.6B) the embedding table is also the output layer and is stored once: one fault pattern per
forward pass serves both uses. Without tied embeddings the output layer is quantized like the other linears.
Normalization weights stay in floating point without errors.

Metric: perplexity on WikiText-2 (raw, test split; windows of --seq-len tokens, first --lm-windows windows).
Training / fine-tuning is not supported (evaluation of the pretrained model only).

Requires PyTorch >= 2.0, transformers, huggingface_hub, pyarrow.
"""
from __future__ import print_function

import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from QuantizedNN import quantize, apply_error_model
from QuantMethods import make_quantized_methods

CHUNK = 16384   # rows per kernel call: the kernel's per-element seed overflows for first dimensions > ~120k


class RowQuantizedWeight(object):
    """Per-row n-bit storage of one weight matrix (rows x cols) and its (faulty) reconstruction."""

    def __init__(self, w, quant, em, bits):
        self.rows, self.cols = w.shape
        self.bits = bits
        self.lo = w.min(1, keepdim=True)[0]
        hi = w.max(1, keepdim=True)[0]
        den = torch.where(hi > self.lo, hi - self.lo, torch.ones_like(hi))
        # every row normalized to [0, 1] -> the tensor-wide quantizer range is [0, 1] -> codes 0 .. 2^bits - 1
        self.codes = quantize((w - self.lo) / den, quant).round().to(torch.uint8)
        self.step = den / (2 ** bits - 1)
        self.em = em
        self.clean = self.codes.float() * self.step + self.lo

    @torch.no_grad()
    def weight(self):
        if self.em.p == 0:
            return self.clean
        out = torch.empty_like(self.clean)
        off = 2 ** (self.bits - 1)
        for a in range(0, self.rows, CHUNK):
            b = min(a + CHUNK, self.rows)
            # every row contains code 0 and code 2^bits - 1, so the error model's encode / decode (which uses the
            # block's min / max) is exact; it returns signed codes -> shift back to unsigned
            c = apply_error_model(self.codes[a:b].float(), self.em) + off
            out[a:b] = c * self.step[a:b] + self.lo[a:b]
        return out


class RowQLinear(nn.Module):
    def __init__(self, rq, bias=None):
        super(RowQLinear, self).__init__()
        self.rq = rq
        self.bias = bias

    def forward(self, x):
        return F.linear(x, self.rq.weight(), self.bias)


class RowQEmbedding(nn.Module):
    """Token embedding; also provides the output layer when the embeddings are tied (one fault pattern per
    forward pass for both uses)."""

    def __init__(self, rq):
        super(RowQEmbedding, self).__init__()
        self.rq, self.cur = rq, None

    def forward(self, ids):
        self.cur = self.rq.weight()
        return F.embedding(ids, self.cur)


class TiedHead(nn.Module):
    def __init__(self, emb):
        super(TiedHead, self).__init__()
        self.emb = [emb]                     # list: not registered as a submodule

    def forward(self, h):
        return F.linear(h, self.emb[0].cur)


class QNN_Qwen3(nn.Module):
    """Pretrained causal LM (default Qwen/Qwen3-0.6B-Base) with per-row `bits`-bit weights and bit errors.

    model.set_error_rate(p) / model.reset_error_rate() set the bit-error rate of all stored codes.
    forward(input_ids, labels=None) is the Hugging Face forward (returns logits and, with labels, the loss).
    """

    def __init__(self, bits=8, hf_model="Qwen/Qwen3-0.6B-Base", name=None, device="cuda"):
        super(QNN_Qwen3, self).__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name = name or "QNN_{}_{}bit".format(hf_model.split("/")[-1], bits)
        self.bits = bits
        self.hf_model = hf_model
        self.tokenizer = AutoTokenizer.from_pretrained(hf_model)
        lm = AutoModelForCausalLM.from_pretrained(hf_model, torch_dtype=torch.float32).to(device).eval()
        for p in lm.parameters():
            p.requires_grad_(False)
        self.quantization, self.error_model = make_quantized_methods(bits)
        self.stored = {}
        tied = bool(getattr(lm.config, "tie_word_embeddings", False))
        for name_, m in list(lm.named_modules()):
            if isinstance(m, nn.Linear) and not (tied and name_ == "lm_head"):
                rq = RowQuantizedWeight(m.weight.data, self.quantization, self.error_model, bits)
                self.stored[name_] = rq
                parent, child = name_.rsplit(".", 1) if "." in name_ else ("", name_)
                setattr(lm.get_submodule(parent) if parent else lm, child, RowQLinear(rq, m.bias))
        emb_old = lm.get_input_embeddings()
        rq = RowQuantizedWeight(emb_old.weight.data, self.quantization, self.error_model, bits)
        self.stored["embed_tokens"] = rq
        emb = RowQEmbedding(rq)
        lm.set_input_embeddings(emb)
        if tied:
            lm.lm_head = TiedHead(emb)
        del emb_old
        torch.cuda.empty_cache()
        self.lm = lm

    @property
    def method(self):
        return {"type": "flip", "p": self.error_model.p}

    def set_error_rate(self, p):
        self.error_model.updateErrorModel(p)

    def reset_error_rate(self):
        self.error_model.resetErrorModel()

    def num_stored_weights(self):
        return sum(rq.rows * rq.cols for rq in self.stored.values())

    def forward(self, input_ids, labels=None):
        return self.lm(input_ids, labels=labels)


def wikitext2_ids(tokenizer, split="test"):
    """WikiText-2 (raw) of the Hugging Face hub, joined with blank lines and tokenized (as lm-eval / GPTQ)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    f = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/{}-00000-of-00001.parquet".format(split),
                        repo_type="dataset")
    return tokenizer("\n\n".join(pq.read_table(f).column("text").to_pylist()), return_tensors="pt").input_ids[0]


def windows(ids, seq_len, n):
    """the first n non-overlapping windows of seq_len tokens"""
    k = min(n, len(ids) // seq_len)
    return [ids[i * seq_len:(i + 1) * seq_len] for i in range(k)]


@torch.no_grad()
def perplexity(model, seqs, device="cuda"):
    """exp(mean token NLL) over the windows; a fresh fault pattern per window (forward pass)"""
    nll, n = 0.0, 0
    for x in seqs:
        x = x.unsqueeze(0).to(device)
        v = model(x, labels=x).loss.item()
        nll += (v if math.isfinite(v) else 1e3) * (x.shape[1] - 1)
        n += x.shape[1] - 1
    return math.exp(min(nll / n, 700))


def run(args):
    """Entry point of run_master.py for task 'lm': clean perplexity and the bit-error sweep."""
    if args.train_model:
        print("Note: training is not supported for language models; evaluating the pretrained model "
              "(use --train-model=0 to silence this note).")
    torch.cuda.set_device(args.gpu_num)
    t0 = time.time()
    model = QNN_Qwen3(bits=args.bits, hf_model=args.hf_model)
    seqs = windows(wikitext2_ids(model.tokenizer, "test"), args.seq_len, args.lm_windows)
    print("Config: model={} ({}) bits={} (per row) dataset=WIKITEXT2 windows={} x {} tokens, "
          "stored weights {:.1f} M ({:.0f}s)".format(args.model, args.hf_model, args.bits, len(seqs), args.seq_len,
                                                    model.num_stored_weights() / 1e6, time.time() - t0))
    model.reset_error_rate()
    clean = perplexity(model, seqs)
    print("clean perplexity {:.3f}".format(clean))
    sweep = []
    if args.test_errors:
        for p in args.error_rates:
            vals = []
            for _ in range(args.test_errors if p > 0 else 1):
                model.set_error_rate(p)
                vals.append(perplexity(model, seqs))
                model.reset_error_rate()
            sweep.append({"perror": p, "perplexities": vals})
            print("bit error rate {:.1e}: perplexity {} (mean {:.4g}, {:.2f}x clean) ({:.0f}s)".format(
                p, " ".join("{:.4g}".format(v) for v in vals), float(np.mean(vals)), float(np.mean(vals)) / clean,
                time.time() - t0), flush=True)
    result = {"model": model.name, "arch": args.model, "hf_model": args.hf_model, "type": "quantized",
              "bits": args.bits, "granularity": "row", "dataset": "WIKITEXT2", "seq_len": args.seq_len,
              "windows": len(seqs), "clean_perplexity": clean, "test_error": sweep}
    exp = os.path.join(os.path.abspath(args.output_dir), "experiments", model.name,
                       "results-" + time.strftime("%d-%m-%Y-%H:%M:%S"))
    os.makedirs(exp, exist_ok=True)
    with open(os.path.join(exp, "results.jsonl"), "a") as f:
        json.dump(result, f)
        f.write("\n")
    print("Successfully stored results in %s" % os.path.join(exp, "results.jsonl"))
    return result
