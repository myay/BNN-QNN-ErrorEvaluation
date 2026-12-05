# BNN-QNN-ErrorEvaluation
A framework for training and evaluating Binarized (BNN) and Quantized Neural Networks (QNN) under bit errors in
the stored weights. Training, error-aware training and fault-injection campaigns run through one script,
`run_master.py`, with CUDA kernels for binarization, quantization and bit-flip injection.

The model zoo covers CNNs trained from scratch (VGG3, VGG7, ResNet-18, MobileNetV2, as BNN and/or 2-8-bit QNN), a
keyword-spotting DS-CNN on audio (Speech Commands, BNN and QNN), a pretrained vision transformer (DeiT-Tiny, 8 bit) and a pretrained language model (Qwen3-0.6B, 8 bit, per-row
quantization). For each model the README lists the training schedule and how robust it is, i.e. which bit error
rates are worth sweeping.

* [Installation](#installation)
* [Model zoo](#model-zoo)
* [Example commands](#example-commands)
* [Hyperparameters and schedules](#hyperparameters-and-schedules)
* [Robustness: which bit error rates to test](#robustness-which-bit-error-rates-to-test)
* [Fault model](#fault-model)
* [Outputs and summary tables](#outputs-and-summary-tables)
* [Known issues](#known-issues)
* [Open improvements](#open-improvements)
* [Code structure](#code-structure)

## Installation

Tested setup: Python 3.11, PyTorch 2.5.1 (CUDA 12.4), torchvision 0.20.1, NVIDIA A100 (driver 570). The CNN/BNN
part also runs with the original setup (Python 3.6, PyTorch 1.4/1.5, CUDA 10.1); DeiT and Qwen3 need
PyTorch >= 2.0.

1. Install PyTorch for your CUDA version (https://pytorch.org/get-started/locally/), then
   `pip install -r requirements.txt`. For DeiT and Qwen3 also `pip install -r requirements-transformers.txt`
   (timm, transformers, huggingface_hub, pyarrow), for the keyword-spotting DS-CNN `pip install -r
   requirements-audio.txt` (torchaudio; install the build that matches your torch version, otherwise pip replaces
   torch).
2. Build the four CUDA kernels (binarization, quantization and their bit-flip variants). They need the CUDA toolkit
   (nvcc) of the CUDA version PyTorch was built with and pybind11:
   ```
   cd code/cuda && ./install_kernels.sh
   ```
   With a recent setuptools (where `setup.py install` is deprecated) build them with pip instead, in the
   environment that runs the experiments (`CUDA_HOME` = the toolkit, `TORCH_CUDA_ARCH_LIST` = your GPU, e.g. 8.0 for
   A100, 8.6 for RTX 30xx):
   ```
   cd code/cuda
   for d in binarizationPM1 binarizationPM1FI quantization quantizationFI; do
     (cd $d && TORCH_CUDA_ARCH_LIST=8.0 python -m pip install --no-build-isolation . && rm -rf build *.egg-info)
   done
   ```
   The kernels run on the GPU only; training and evaluation need a CUDA device.
3. Datasets (`--data-dir`, default `data`): MNIST, FashionMNIST, KMNIST, SVHN, CIFAR-10/100 are downloaded
   automatically. Imagenette must be in `<data-dir>/imagenette2/{train,val}` (https://github.com/fastai/imagenette,
   full-size version, resized to 64x64 on the fly). ImageNet-1k must be in
   `<data-dir>/imagenet/{ILSVRC2012_img_train,ILSVRC2012_img_val}` with one folder per class (a symlink to an
   existing copy is fine). WikiText-2 and the pretrained DeiT / Qwen3 weights are downloaded from the Hugging Face
   hub on first use (cached in `~/.cache/huggingface`; set `HF_HOME` to move the cache). Speech Commands v2
   (2.4 GB) is downloaded to `<data-dir>/SpeechCommands/` on first use; the first run decodes the selected clips
   once into a cache of 1.3 GB there (about 1 min).

Quick check that everything works (about 20 s on an A100, needs no data except FashionMNIST, ~30 MB):
```
python3 scripts/smoke_test.py
```
It checks that the kernels flip bits at the requested rate, builds every model of the zoo and runs one training
step and forward passes without and with bit errors on random inputs (output shape, finite gradients, Clippy
clipping, that the error rate reaches every quantized layer and that resetting it restores the clean output), and
trains BNN and 4-bit QNN `vgg3` for 300 batches on FashionMNIST (clean accuracy >= 75 %, near chance at p = 0.3).
Options: `--only vgg3,dscnn` (subset), `--no-accuracy` (no data at all), `--datasets` (one real test batch of every
model's default dataset that is on disk), `--lm` (Qwen3-0.6B, downloads ~1.2 GB), `-v` (tracebacks). Exit code 1
if a check failed; run it after changing the models or the framework. One full `run_master.py` pass:
```
python3 run_master.py --model=vgg3 --type=binary --epochs=1 --dry-run --error-rates=0,0.05
```

## Model zoo

| `--model` | `--type` | dataset (default) | input | trained | weights in memory | quantized layers |
|---|---|---|---|---|---|---|
| `fc` | binary | FashionMNIST | 1x28x28 | from scratch | 5.8 M | 3 linear |
| `vgg3` | binary, quantized (2-8 bit) | FashionMNIST | 1x28x28 | from scratch | 6.5 M | 2 conv + 2 linear |
| `vgg7` | binary, quantized (2-8 bit) | SVHN | 3x32x32 | from scratch | 3.2 M | 6 conv + 2 linear |
| `vgg7_wide` | binary | CIFAR-10 | 3x32x32 | from scratch | 13.0 M | 6 conv + 2 linear |
| `resnet18` | binary | Imagenette | 3x64x64 | from scratch | 11.2 M | 20 conv + 1 linear |
| `resnet18` | quantized (2-8 bit) | Imagenette | 3x64x64 | from scratch | 11.2 M | 20 conv + 1 linear |
| `mobilenetv2` | binary | Imagenette | 3x64x64 | from scratch | 8.7 M (width 2) | 52 conv + 1 linear |
| `mobilenetv2` | quantized (2-8 bit) | CIFAR-10 | 3x32x32 | from scratch | 0.12 M | 10 conv + 1 linear |
| `mobilenetv2_2x` | quantized (2-8 bit) | CIFAR-10 | 3x32x32 | from scratch | 0.2 M | 10 conv + 1 linear |
| `deit_tiny` | quantized (2-8 bit, default 8) | ImageNet-1k | 3x224x224 | fine-tuned from timm | 5.7 M | patch embedding + 48 linear + head |
| `dscnn` | binary | Speech Commands v2 (12 kw.) | 1x49x10 MFCC | from scratch | 1.6 M (width 2) | 11 conv + 1 linear |
| `dscnn` | quantized (2-8 bit, default 8) | Speech Commands v2 (12 kw.) | 1x49x10 MFCC | from scratch | 0.42 M | 11 conv + 1 linear |
| `qwen3_0.6b` | quantized (2-8 bit, default 8, per row) | WikiText-2 | 2048 tokens | pretrained, evaluation only | 596 M | 196 linear + tied embedding |

* The BNN `resnet18` is the binarized ResNet-18 of
  [SPICE-Torch](https://github.com/myay/SPICE-Torch/blob/main/code/python/Models.py) (basic blocks without bias,
  max-pool before stage 4 and at the end), with the bit-error model attached to all binarized layers and a learnable
  output scale as in the other BNNs. The QNN `resnet18` is a different, CIFAR-style ResNet-18 (ReLU, average pool).
* The BNN `mobilenetv2` is a full MobileNetV2 (17 inverted-residual blocks, strides adapted to 64x64 inputs, total
  stride 8) at width 2. All convolutions (including depthwise) and the classifier, also the first and the last layer,
  have {-1,+1} weights with bit errors, and every conv except the stem sees {-1,+1} inputs; this is the hardest
  setting on purpose (worst case). The block outputs (linear bottlenecks) and the shortcuts, including one around
  each depthwise conv (Bi-Real-Net style), stay real-valued. `--model-args=width=1` gives the 2.2 M-parameter
  variant (about 6 points lower), `--model-args=dw_shortcut=0` removes the depthwise shortcuts. The QNN
  `mobilenetv2` is the reduced CIFAR-10 network of the MCEL paper.
* For `resnet18`, `mobilenetv2`, `dscnn`, `vgg3` and `vgg7` the `--type` must be given.
* `dscnn` is the DS-CNN-L of "Hello Edge" (Zhang et al., 2017): a 10x4 conv and 5 depthwise-separable blocks with 276
  channels, global average pool, FC; `--model-args=size=S` gives the 64-channel MLPerf Tiny DS-CNN-S. Task: 12-class
  keyword spotting on Speech Commands v2 as in Hello Edge / MLPerf Tiny (10 keywords, "silence", "unknown"; 10 MFCCs
  of 40 mel bands, 30 ms window, 20 ms hop; official test list, 4,888 clips; details in `code/python/kws.py`). The
  BNN (width 2) binarizes all weights including the first and last layer and all inputs except those of the first
  conv; at width 1 it reaches about 5 points less (`--model-args=width=1`). The 8-bit DS-CNN-L reaches 94.7 %, close
  to the 95.4 % of the floating-point DS-CNN-L in Hello Edge.
* `--model-args=k=v,...` passes extra constructor arguments to the model class (e.g. `width`, `head_width`).
* `deit_tiny` computes exactly as timm's `deit_tiny_patch16_224` (72.2 % top-1 in float32) but its patch embedding,
  attention and MLP linears and the head are stored as 8-bit codes with bit errors; codes are mapped back to values
  through each tensor's min/max (no BatchNorm absorbs the scale here). LayerNorms, class token and position
  embedding stay in floating point.
* `qwen3_0.6b` loads `Qwen/Qwen3-0.6B-Base` (any causal LM with `--hf-model`), stores every linear layer and the tied
  embedding/output table as codes with one quantization range per output row, and measures perplexity on
  WikiText-2. Fine-tuning is not supported.

## Example commands

All commands are run from the repository root. Add `--data-dir=<path>` if the datasets are not in `./data`,
`--gpu-num=N` to select a GPU, `--save-model` to keep the trained weights, and `--verbosity=min` for a short log.
`--test-errors=N` repeats every error rate N times (fresh fault patterns); `--error-rates` sets the sweep (see the
robustness table for good ranges).

### BNNs (all binarized models, default schedules)
```
# FC (3 layers) on FashionMNIST
python3 run_master.py --model=fc --type=binary --test-errors=5 --error-rates=0,0.003,0.01,0.03,0.05,0.1,0.15,0.2,0.3

# VGG3 on FashionMNIST
python3 run_master.py --model=vgg3 --type=binary --test-errors=5 --error-rates=0,0.002,0.005,0.01,0.02,0.03,0.05,0.1,0.15,0.2

# VGG7 on SVHN
python3 run_master.py --model=vgg7 --type=binary --test-errors=5 --error-rates=0,0.001,0.003,0.01,0.02,0.03,0.05,0.1,0.15

# wide VGG7 on CIFAR-10
python3 run_master.py --model=vgg7_wide --type=binary --test-errors=5 --error-rates=0,0.001,0.003,0.01,0.02,0.03,0.05,0.07,0.1,0.15

# ResNet-18 on Imagenette 64x64 (SPICE-Torch schedule: 300 epochs; use --num-workers for JPEG decoding)
python3 run_master.py --model=resnet18 --type=binary --num-workers=8 --save-model --test-errors=5 \
    --error-rates=0,0.001,0.003,0.01,0.02,0.03,0.05,0.07,0.1,0.15

# MobileNetV2 (width 2) on Imagenette 64x64 (200 epochs, ~1.6 h on an A100)
python3 run_master.py --model=mobilenetv2 --type=binary --num-workers=8 --save-model --test-errors=5 \
    --error-rates=0,0.001,0.003,0.01,0.02,0.03,0.05,0.07,0.1,0.15

# DS-CNN-L (width 2) on Speech Commands v2, keyword spotting (100 epochs, ~15 min on an A100)
python3 run_master.py --model=dscnn --type=binary --num-workers=8 --save-model --test-errors=5 \
    --error-rates=0,0.001,0.003,0.01,0.02,0.03,0.05,0.07,0.1,0.15
```

### QNNs with 8-bit weights (one command per model)
```
# VGG3 on FashionMNIST
python3 run_master.py --model=vgg3 --type=quantized --bits=8 --test-errors=5 \
    --error-rates=0,0.0001,0.0003,0.001,0.003,0.005,0.01,0.02,0.05

# VGG7 on SVHN
python3 run_master.py --model=vgg7 --type=quantized --bits=8 --test-errors=5 \
    --error-rates=0,0.00003,0.0001,0.0003,0.001,0.002,0.003,0.005,0.01,0.02

# ResNet-18 on Imagenette 64x64
python3 run_master.py --model=resnet18 --type=quantized --bits=8 --num-workers=8 --test-errors=5 \
    --error-rates=0,0.00001,0.00003,0.0001,0.0003,0.001,0.003,0.01,0.02

# MobileNetV2 (reduced) on CIFAR-10, and its variant with a 4x wider head
python3 run_master.py --model=mobilenetv2 --type=quantized --bits=8 --test-errors=5 \
    --error-rates=0,0.000003,0.00001,0.00003,0.0001,0.0003,0.001,0.003,0.01
python3 run_master.py --model=mobilenetv2_2x --bits=8 --test-errors=5 \
    --error-rates=0,0.000003,0.00001,0.00003,0.0001,0.0003,0.001,0.003,0.01

# DeiT-Tiny on ImageNet-1k: fine-tune the pretrained weights with 8-bit weights in the loop (5 epochs on 300k
# random training images, ~35 min on an A100), then sweep on 10k random validation images
python3 run_master.py --model=deit_tiny --save-model --test-errors=3 \
    --error-rates=0,0.000003,0.00001,0.00003,0.0001,0.0003,0.001
# ... or only evaluate the pretrained weights, quantized to 8 bit, without fine-tuning (~5 min)
python3 run_master.py --model=deit_tiny --train-model=0 --test-errors=3 \
    --error-rates=0,0.000003,0.00001,0.00003,0.0001,0.0003,0.001

# DS-CNN-L on Speech Commands v2, keyword spotting (100 epochs, ~15 min on an A100)
python3 run_master.py --model=dscnn --type=quantized --bits=8 --num-workers=8 --test-errors=5 \
    --error-rates=0,0.0001,0.0003,0.001,0.002,0.003,0.005,0.01,0.02

# Qwen3-0.6B-Base on WikiText-2 (perplexity, 32 windows of 2048 tokens; evaluation only, ~10 min on an A100)
python3 run_master.py --model=qwen3_0.6b --train-model=0 --test-errors=2 \
    --error-rates=0,0.000003,0.00001,0.00003,0.0001,0.0003,0.001,0.003,0.01
```
Other bit widths: `--bits=2..8` (e.g. `--bits=4` for the 4-bit CNNs of the MCEL paper).

### Error-aware training and evaluation of a saved model
```
# train with bit errors injected in every forward pass (here 1 %), then sweep
python3 run_master.py --model=vgg3 --type=quantized --bits=4 --train-error-rate=0.01 --save-model
# evaluate a saved model under bit errors, without training
python3 run_master.py --model=vgg7 --type=quantized --bits=8 --train-model=0 \
    --load-model-path=vgg7_quantized_8bit.pt --test-errors=10
```
Losses: `--criterion=celm` (default; margin-based cross-entropy MCEL, margin `--margin-param`, 0 = plain
cross-entropy), `cel` (cross-entropy) and `mhl` (modified hinge loss for BNNs, `--margin-param` > 0).

## Hyperparameters and schedules

All models are trained with the default loss `--criterion=celm --margin-param=0`: MCEL with margin m = 0, i.e.
cross-entropy on the logits after a soft clamp to [-100, 100] (100 tanh(z / 100)), which is effectively plain
cross-entropy (`--criterion=cel`). Margins (`--margin-param` > 0) and the hinge loss (`--criterion=mhl`) are options,
not defaults; with `mhl --margin-param=128` the BNN VGG3 / VGG7 reached about 1 / 9 points less accuracy here.

Options that are not given take the model-specific defaults below (`python3 run_master.py --help` prints the same
table). The learning rate follows StepLR (multiplied by `gamma` every `step` epochs) unless the scheduler is
cosine. All BNN and QNN models start from random initialization; `deit_tiny` and `qwen3_0.6b` start from
pretrained weights.

| model | type | dataset | bits (default) | optimizer | loss | batch | epochs | lr | schedule | weight decay | grad. clip | data |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `fc` | binary | FashionMNIST | 1 | Clippy | MCEL, m=0 | 256 | 100 | 1e-3 | step 25, x0.5 | 0 | - | full |
| `vgg3` | binary | FashionMNIST | 1 | Clippy | MCEL, m=0 | 256 | 50 | 1e-3 | step 5, x0.5 | 0 | - | full |
| `vgg3` | quantized | FashionMNIST | 4 | Clippy | MCEL, m=0 | 256 | 10 | 1e-4 | step 5, x0.5 | 0 | - | full |
| `vgg7` | binary | SVHN | 1 | Clippy | MCEL, m=0 | 256 | 100 | 1e-3 | step 10, x0.5 | 0 | - | full |
| `vgg7` | quantized | SVHN | 8 | Adam | MCEL, m=0 | 256 | 50 | 1e-3 | step 5, x0.25 | 0 | - | full |
| `vgg7_wide` | binary | CIFAR-10 | 1 | Clippy | MCEL, m=0 | 256 | 200 | 1e-3 | step 50, x0.5 | 0 | - | full |
| `resnet18` | binary | Imagenette 64 | 1 | Clippy | MCEL, m=0 | 128 | 300 | 1e-3 | step 50, x0.5 | 0 | - | full |
| `resnet18` | quantized | Imagenette 64 | 4 | Adam | MCEL, m=0 | 64 | 50 | 1e-3 | step 10, x0.5 | 0 | - | full |
| `mobilenetv2` | binary | Imagenette 64 | 1 | Clippy | MCEL, m=0 | 128 | 200 | 1e-3 | step 50, x0.5 | 0 | - | full |
| `mobilenetv2` | quantized | CIFAR-10 | 4 | Adam | MCEL, m=0 | 128 | 100 | 1e-3 | step 10, x0.5 | 0 | - | full |
| `mobilenetv2_2x` | quantized | CIFAR-10 | 4 | Adam | MCEL, m=0 | 128 | 100 | 1e-3 | step 10, x0.5 | 0 | - | full |
| `deit_tiny` | quantized | ImageNet-1k | 8 | AdamW | MCEL, m=0 | 128 | 5 | 1e-5 | cosine | 0.05 | 1.0 | 300k train / 10k test images |
| `dscnn` | binary | Speech Commands v2 | 1 | Clippy | MCEL, m=0 | 256 | 100 | 1e-3 | step 25, x0.5 | 0 | - | full |
| `dscnn` | quantized | Speech Commands v2 | 8 | Adam | MCEL, m=0 | 256 | 100 | 1e-3 | step 25, x0.5 | 0 | - | full |
| `qwen3_0.6b` | quantized | WikiText-2 | 8 | - | - | - | - | - | - | - | - | 32 x 2048 test tokens |

Augmentation: CIFAR random crop (pad 4) + flip; Imagenette resize to 64x64 + flip; ImageNet RandomResizedCrop(224)
+ flip for training and resize 248 / center crop 224 for testing (timm DeiT); Speech Commands time shift (+-100 ms)
+ background noise (p = 0.8, volume <= 0.1) for training; MNIST-type and SVHN none.
"Clippy" is Adam with the latent conv / linear weights clipped to [-1, 1] after every step (standard for BNNs).
All BNN schedules run until the test accuracy has converged. The bit width of a quantized model is a free choice
(`--bits=2..8`); the schedule does not change with it.

Schedules used in our papers (override the defaults on the command line):
* MCEL paper (Fig. 3, `scripts/run_paper_fig3.py`): Adam for all, VGG3 100 epochs (bs 256, step 10, x0.5), VGG7 QNN
  50 epochs (bs 256, step 5, x0.25), VGG7 BNN 100 epochs (step 10, x0.5), MobileNetV2 and ResNet-18 100 epochs (bs 128,
  step 10, x0.5), lr 1e-3.
* Selective-redundancy study (4-bit CNNs, VGG7 / MobileNetV2 / ResNet-18): `--criterion=cel --epochs=20
  --step-size=8 --gamma=0.5` (other options default), followed by a BatchNorm-statistics recalibration on training
  data; DeiT-Tiny as in the table above.

## Robustness: which bit error rates to test

Measured with the commands above (default schedules, seed 1, loss MCEL with m = 0, i.e. effectively plain
cross-entropy, no margin and no hinge loss; plain training without bit errors; 3 fault patterns per error rate). `p_tol(delta)` is the largest bit error rate at which the mean accuracy drops by at most `delta`
percentage points from the clean accuracy (Qwen3: perplexity increase of at most `delta` percent), log-interpolated
between the evaluated rates. Error rates are per stored bit: per binarized weight for BNNs, per bit of each n-bit
code for QNNs. A sweep is informative from about `p_tol(0.5)` / 3 up to the rate where the network collapses.

| model | type | dataset | clean | p_tol(0.5) | p_tol(1) | p_tol(2) | p_tol(5) | useful sweep range |
|---|---|---|---|---|---|---|---|---|
| `fc` | binary | FashionMNIST | 89.41 % | 1.9e-2 | 3.0e-2 | 4.8e-2 | 8.5e-2 | 3e-3 .. 0.3 |
| `vgg3` | binary | FashionMNIST | 89.74 % | 6.5e-3 | 1.4e-2 | 2.8e-2 | 4.8e-2 | 2e-3 .. 0.2 |
| `vgg7` | binary | SVHN | 90.37 % | 5.1e-3 | 1.0e-2 | 1.8e-2 | 3.2e-2 | 1e-3 .. 0.15 |
| `vgg7_wide` | binary | CIFAR-10 | 87.78 % | 4.2e-3 | 1.0e-2 | 1.6e-2 | 2.6e-2 | 1e-3 .. 0.15 |
| `resnet18` | binary | Imagenette 64 | 69.10 % | 3.6e-3 | 7.6e-3 | 1.4e-2 | 3.7e-2 | 1e-3 .. 0.2 |
| `mobilenetv2` | binary | Imagenette 64 | 68.87 % | 1.8e-3 | 3.1e-3 | 8.3e-3 | 1.4e-2 | 5e-4 .. 0.1 |
| `vgg3` | 8 bit | FashionMNIST | 91.02 % | 3.1e-4 | 4.4e-4 | 8.3e-4 | 4.2e-3 | 1e-4 .. 0.05 |
| `vgg7` | 8 bit | SVHN | 93.95 % | 1.9e-4 | 3.5e-4 | 6.5e-4 | 1.5e-3 | 3e-5 .. 0.02 |
| `resnet18` | 8 bit | Imagenette 64 | 78.86 % | 4.7e-5 | 8.9e-5 | 1.5e-4 | 3.6e-4 | 1e-5 .. 0.02 |
| `mobilenetv2` | 8 bit | CIFAR-10 | 83.39 % | < 1e-5 | 1.3e-5 | 2.8e-5 | 1.7e-4 | 3e-6 .. 0.01 |
| `mobilenetv2_2x` | 8 bit | CIFAR-10 | 83.29 % | < 1e-5 | 2.0e-5 | 4.6e-5 | 1.6e-4 | 3e-6 .. 0.01 |
| `deit_tiny` | 8 bit | ImageNet-1k (10k val.) | 72.54 % | 1.9e-5 | 3.3e-5 | 5.6e-5 | 1.3e-4 | 3e-6 .. 1e-3 |
| `dscnn` | binary | Speech Commands v2 | 90.02 % | 5.2e-3 | 8.8e-3 | 1.3e-2 | 2.2e-2 | 1e-3 .. 0.15 |
| `dscnn` | 8 bit | Speech Commands v2 | 94.72 % | 3.1e-4 | 6.0e-4 | 1.2e-3 | 2.3e-3 | 1e-4 .. 0.02 |
| `qwen3_0.6b` | 8 bit (per row) | WikiText-2 | ppl 12.80 | < 1e-5 | 1.2e-5 | 2.3e-5 | 5.0e-5 | 3e-6 .. 3e-3 |

"< 1e-5": the budget is already exceeded at the smallest evaluated rate (1e-5). "Useful sweep range": from about
`p_tol(0.5)` / 3 to the rate where the accuracy is close to chance (perplexity > 100x clean). The table is printed
from the `results.jsonl` files by `python3 scripts/tolerance_table.py <output dir> --deltas 0.5,1,2,5`.

The numbers are for one seed and the default schedules; seeds, longer training, error-aware training
(`--train-error-rate`) or the margin loss (`--criterion=celm --margin-param>0`) move them by up to an order of
magnitude, and lower bit widths tolerate higher rates per bit (fewer high-order bits). Use them to place a sweep, not
as reference results.

## Fault model

* **Where:** the weights and biases of every binarized/quantized conv and linear layer, as stored (BNN: the sign
  bit of each weight; QNN: every bit of each unsigned n-bit code). Activations, BatchNorm/LayerNorm parameters,
  the output scale, quantization ranges and (DeiT) class token / position embedding are fault-free.
* **What:** independent, symmetric bit flips (0->1 and 1->0 with the same probability p), drawn by the CUDA kernels
  (`binarizePM1FI`, `quantizationFI.bfi_8bit`).
* **When:** a fresh fault pattern in every forward pass, i.e. per test batch (per window for Qwen3); repeat with
  `--test-errors` to average over patterns. `--train-error-rate` injects faults during training as well
  (error-aware training).
* **Quantization:** QNN weights are quantized uniformly with the tensor's min/max (CNNs, DeiT) or each row's min/max
  (Qwen3). CNN layers compute with the integer codes (BatchNorm absorbs the scale), DeiT and Qwen3 map the codes back
  to values.

## Outputs and summary tables

* `<output-dir>/experiments/<model>/results-<time>/results.jsonl`: settings, test accuracy per epoch, and the
  accuracies (Qwen3: perplexities) of the bit-error sweep.
* The sweep as lines `<bit error rate in %> <mean> <max-mean> <mean-min>` on the console (pgfplots error bars).
* `output-margins.txt` / `margins_vs_batches.png`: mean logit margin (top-1 minus top-2) per epoch.
* The trained model with `--save-model` (default name `<model>_<type>[_<bits>bit].pt`).
* `python3 scripts/tolerance_table.py <output-dir> [--deltas 0.5,1,2,5] [--markdown]` prints the table of the
  robustness section for your own runs.

`scripts/run_paper_fig3.py` runs all experiments of Fig. 3 of
[MCEL](https://arxiv.org/abs/2603.05048) (2-, 4- and 8-bit QNNs and BNNs on FashionMNIST/VGG3, SVHN/VGG7,
CIFAR10/MobileNetV2 and Imagenette/ResNet18 with CEL, MCEL and MHL) and `scripts/plot_error_tolerance.py` plots
them:
```
python3 scripts/run_paper_fig3.py --print-only                     # list all commands
python3 scripts/run_paper_fig3.py --profile smoke                  # every case once, 1 training batch
python3 scripts/run_paper_fig3.py --profile quick --only qnn4_     # 4-bit networks, 10 epochs
python3 scripts/plot_error_tolerance.py paper_runs                 # figure, tikz data and summary
```

## Known issues

* The bit-flip kernels are seeded from the clock: results under bit errors vary from run to run even with a fixed
  `--seed` (use `--test-errors`). `--deterministic` makes the training itself reproducible.
* Imagenette uses a random horizontal flip also for the test set (kept for comparability with earlier results).
* `Utils.Clippy` used the non-in-place `clamp` until 2026-12 and therefore behaved exactly like Adam; it now clips
  the conv / linear weights in place. Results of earlier Clippy runs are Adam results.
* The bit-flip kernel derives a per-element seed from the element's index; for tensors whose first dimension is
  larger than about 120,000 the seed overflows and fewer bits are flipped. `llm.py` therefore injects faults in
  blocks of 16,384 rows (the Qwen3 embedding has 151,936 rows); keep this in mind for other very large tensors.
* `--test-batch-size` changes how often a fresh fault pattern is drawn (once per batch), not the error rate.

## Open improvements

Suggestions for extending the zoo (not done yet):

* **Several training seeds.** Every row of the robustness table comes from one trained model (seed 1). Training
  e.g. 3 seeds per model and reporting mean +- std of the clean accuracy and of `p_tol` would show which
  differences between methods are larger than the seed-to-seed variation.
* **Released checkpoints.** Publishing the trained models (all CNNs together are well below 200 MB, e.g. as a
  GitHub release) would let users start fault-injection campaigns with `--load-model-path` without retraining, and
  make the table reproducible up to the fault-pattern noise.
* **Speech Commands download.** `kws.py` downloads over http without a checksum and extracts with
  `tarfile.extractall` without `filter="data"` (Python >= 3.12 warns). Use https, verify a sha256 and pass the
  filter.
* **Reproducible fault patterns.** The bit-flip kernels are seeded from the clock (see Known issues); a seed
  argument in `code/cuda` would make sweeps of a fixed checkpoint repeatable. Until then, compare means over
  `--test-errors` >= 5 fault patterns.
* **Error-aware training rows.** The table has plain training only; adding e.g. BNN and 8-bit `vgg3` trained with
  `--train-error-rate` would show the effect of the most common baseline.
* **Lower bit widths.** All QNN rows are 8 bit; 4-bit rows (e.g. `vgg3`, `vgg7`, `dscnn`) would cover the setting
  most bit-error papers use.
* **Quickstart.** A five-line quickstart at the top of this README (install, one train-and-sweep command, the
  summary table).

## Code structure

* `run_master.py`: command line, training and bit-error evaluation (classification); dispatches language models to
  `code/python/llm.py`
* `code/python/models.py`: all image networks (`get_model(name, type, bits)`), the model registry with the
  defaults above, and the value-preserving quantized layers of DeiT (`DequantLinear`, `DequantConv2d`)
* `code/python/llm.py`: per-row quantized language models with bit errors, WikiText-2 perplexity
* `code/python/Datasets.py`: datasets, data loaders, fixed random subsets
* `code/python/kws.py`: Speech Commands v2 keyword-spotting dataset (12 classes, MFCC features)
* `code/python/TrainTest.py`: training, testing and the bit-error sweep
* `code/python/QuantMethods.py`: wrappers around the binarization/quantization and error-injection kernels
* `code/python/QuantizedNN.py`, `code/python/Utils.py`: quantized layers, losses and helpers
* `code/cuda/`: CUDA kernels
* `scripts/`: experiments of the MCEL paper, plotting, `tolerance_table.py`, `smoke_test.py`

The code is an extension based on the MNIST example in https://github.com/pytorch/examples/tree/master/mnist.

Please contact me if you have any questions: mikail.yayla@tu-dortmund.de.
