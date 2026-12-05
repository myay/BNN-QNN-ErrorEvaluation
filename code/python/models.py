"""All network definitions and their model-dependent defaults.

Binarized (BNN) and quantized (QNN) variants of an architecture are separate
classes because their structure differs (BNN: Hardtanh + QuantizedActivation,
QNN: ReLU, weights-only quantization). QNN classes take the bit width as a
constructor argument.

Use `get_model(name, kind, bits, ...)` to build a network; it validates the
combination and raises a ValueError listing the valid options otherwise.
`MODEL_REGISTRY` holds every model-dependent detail (default dataset, default bit
width, optimizer, error-rate grid, recommended hyperparameters, ...).

The quantized layers (QuantizedConv2d / QuantizedLinear / QuantizedActivation)
live in QuantizedNN.py, Scale in Utils.py, and the quantization / error-model
wrappers in QuantMethods.py; they are imported, not duplicated.

The classes replace the model classes that were defined inline in the former
run_*.py scripts and in the former Models.py (both removed). Layer attribute
names and layer creation order are kept identical to those, so that
  * the same --seed produces the same initial weights, and
  * state_dicts saved by the former scripts can be loaded into these classes.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from QuantizedNN import (QuantizedLinear, QuantizedConv2d, QuantizedActivation, quantize, apply_error_model,
                         check_quantization)
from Utils import Scale
from QuantMethods import make_binary_methods, make_quantized_methods, VALID_BITS

BINARY = "binary"
QUANTIZED = "quantized"
KINDS = (BINARY, QUANTIZED)


# --------------------------------------------------------------------------
# Base classes
# --------------------------------------------------------------------------
class QuantizedNet(nn.Module):
    """Common plumbing: holds quantization + error model, builds quantized layers."""
    kind = None

    def __init__(self, quantization, error_model, quantize_train=True, quantize_eval=True, name=None):
        super(QuantizedNet, self).__init__()
        self.name = name if name is not None else type(self).__name__
        self.quantization = quantization
        self.error_model = error_model
        self.q_train = quantize_train
        self.q_test = quantize_eval

    @property
    def method(self):
        """Same dict the former run scripts printed as 'Error model'."""
        return {"type": "flip", "p": self.error_model.p}

    def qconv(self, *args, **kwargs):
        return QuantizedConv2d(*args, quantization=self.quantization, error_model=self.error_model,
                               quantize_train=self.q_train, quantize_eval=self.q_test, **kwargs)

    def qlinear(self, *args, **kwargs):
        return QuantizedLinear(*args, quantization=self.quantization, error_model=self.error_model,
                               quantize_train=self.q_train, quantize_eval=self.q_test, **kwargs)

    def qact(self):
        # activations are quantized but (as in all former scripts) not error-injected
        return QuantizedActivation(quantization=self.quantization,
                                   quantize_train=self.q_train, quantize_eval=self.q_test)

    def set_bn_momentum(self, momentum):
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.momentum = momentum


class BinarizedNet(QuantizedNet):
    """Base for {-1,+1} binarized networks (binarizePM1 / binarizePM1FI kernels)."""
    kind = BINARY

    def __init__(self, quantize_train=True, quantize_eval=True, name=None):
        quant, errors = make_binary_methods()
        super(BinarizedNet, self).__init__(quant, errors, quantize_train, quantize_eval, name)
        self.bits = 1


class UniformQuantizedNet(QuantizedNet):
    """Base for uniformly quantized networks with `bits`-bit weights."""
    kind = QUANTIZED

    def __init__(self, bits, quantize_train=True, quantize_eval=True, name=None):
        quant, errors = make_quantized_methods(bits)
        super(UniformQuantizedNet, self).__init__(quant, errors, quantize_train, quantize_eval, name)
        self.bits = bits


# --------------------------------------------------------------------------
# VGG3 (FashionMNIST)
# --------------------------------------------------------------------------
class BNN_VGG3(BinarizedNet):
    """Originally QNN_FMNIST (binarized despite its name) in the removed
    run_vgg3_fashion_quantized.py, and VGG3 in the removed Models.py."""

    def __init__(self, num_classes=10, in_channels=1, input_size=28, scale_init=1e-3,
                 quantize_train=True, quantize_eval=True, name="BNN_FMNIST"):
        super(BNN_VGG3, self).__init__(quantize_train, quantize_eval, name)
        self.htanh = nn.Hardtanh()
        feat = (input_size // 4) ** 2 * 64

        self.conv1 = self.qconv(in_channels, 64, kernel_size=3, padding=1, stride=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.qact1 = self.qact()

        self.conv2 = self.qconv(64, 64, kernel_size=3, padding=1, stride=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.qact2 = self.qact()

        self.fc1 = self.qlinear(feat, 2048)
        self.bn3 = nn.BatchNorm1d(2048)
        self.qact3 = self.qact()

        self.fc2 = self.qlinear(2048, num_classes)
        self.scale = Scale(init_value=scale_init)

    def forward(self, x):
        x = self.qact1(self.htanh(self.bn1(F.max_pool2d(self.conv1(x), 2))))
        x = self.qact2(self.htanh(self.bn2(F.max_pool2d(self.conv2(x), 2))))
        x = torch.flatten(x, 1)
        x = self.qact3(self.htanh(self.bn3(self.fc1(x))))
        x = self.fc2(x)
        return self.scale(x)


class QNN_VGG3(UniformQuantizedNet):
    """New: built from a commented-out 4-bit QNN_FMNIST in the removed
    run_vgg3_fashion_quantized.py; never trained by the former scripts."""

    def __init__(self, bits=4, num_classes=10, in_channels=1, input_size=28, scale_init=1e-3,
                 quantize_train=True, quantize_eval=True, name="QNN_FMNIST"):
        super(QNN_VGG3, self).__init__(bits, quantize_train, quantize_eval, name)
        self.relu = nn.ReLU()
        feat = (input_size // 4) ** 2 * 64

        self.conv1 = self.qconv(in_channels, 64, kernel_size=3, padding=1, stride=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = self.qconv(64, 64, kernel_size=3, padding=1, stride=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.fc1 = self.qlinear(feat, 2048)
        self.bn3 = nn.BatchNorm1d(2048)
        self.fc2 = self.qlinear(2048, num_classes)
        self.scale = Scale(init_value=scale_init)

    def forward(self, x):
        x = self.relu(self.bn1(F.max_pool2d(self.conv1(x), 2)))
        x = self.relu(self.bn2(F.max_pool2d(self.conv2(x), 2)))
        x = torch.flatten(x, 1)
        x = self.relu(self.bn3(self.fc1(x)))
        x = self.fc2(x)
        return self.scale(x)


# --------------------------------------------------------------------------
# VGG7 (SVHN)
# --------------------------------------------------------------------------
VGG7_CHANNELS = (64, 64, 128, 128, 256, 256)
VGG7_POOL_AFTER = (2, 4, 6)


class BNN_VGG7(BinarizedNet):
    """Originally BNN_VGG7_SVHN in the removed run_vgg7_svhn_binarized.py."""

    def __init__(self, num_classes=10, in_channels=3, input_size=32, scale_init=1e-5,
                 quantize_train=True, quantize_eval=True, name="BNN_VGG7_SVHN"):
        super(BNN_VGG7, self).__init__(quantize_train, quantize_eval, name)
        self.htanh = nn.Hardtanh()
        cin = in_channels
        for i, cout in enumerate(VGG7_CHANNELS, 1):
            setattr(self, "conv%d" % i, self.qconv(cin, cout, kernel_size=3, padding=1, stride=1))
            setattr(self, "bn%d" % i, nn.BatchNorm2d(cout))
            setattr(self, "qact%d" % i, self.qact())
            cin = cout
        self.fc1 = self.qlinear(cin * (input_size // 8) ** 2, 512)
        self.bn7 = nn.BatchNorm1d(512)
        self.qact7 = self.qact()
        self.fc2 = self.qlinear(512, num_classes)
        self.scale = Scale(init_value=scale_init)

    def forward(self, x):
        for i in range(1, len(VGG7_CHANNELS) + 1):
            x = getattr(self, "conv%d" % i)(x)
            x = getattr(self, "bn%d" % i)(x)
            x = self.htanh(x)
            x = getattr(self, "qact%d" % i)(x)
            if i in VGG7_POOL_AFTER:
                x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = self.qact7(self.htanh(self.bn7(self.fc1(x))))
        x = self.fc2(x)
        return self.scale(x)


class QNN_VGG7(UniformQuantizedNet):
    """Originally QNN_VGG7_SVHN in the removed run_vgg7_svhn_quantized.py."""

    def __init__(self, bits=8, num_classes=10, in_channels=3, input_size=32, scale_init=1e-3,
                 quantize_train=True, quantize_eval=True, name="QNN_VGG7_SVHN"):
        super(QNN_VGG7, self).__init__(bits, quantize_train, quantize_eval, name)
        self.relu = nn.ReLU(inplace=True)
        cin = in_channels
        for i, cout in enumerate(VGG7_CHANNELS, 1):
            setattr(self, "conv%d" % i, self.qconv(cin, cout, kernel_size=3, padding=1, stride=1))
            setattr(self, "bn%d" % i, nn.BatchNorm2d(cout))
            cin = cout
        self.fc1 = self.qlinear(cin * (input_size // 8) ** 2, 512)
        self.bn7 = nn.BatchNorm1d(512)
        self.fc2 = self.qlinear(512, num_classes)
        self.scale = Scale(init_value=scale_init)

    def forward(self, x):
        for i in range(1, len(VGG7_CHANNELS) + 1):
            x = getattr(self, "conv%d" % i)(x)
            x = getattr(self, "bn%d" % i)(x)
            x = self.relu(x)
            if i in VGG7_POOL_AFTER:
                x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = self.relu(self.bn7(self.fc1(x)))
        x = self.fc2(x)
        return self.scale(x)


# --------------------------------------------------------------------------
# Wide VGG7 (CIFAR10) and fully connected BNN
# --------------------------------------------------------------------------
VGG7_WIDE_CHANNELS = (128, 128, 256, 256, 512, 512)


class BNN_VGG7Wide(BinarizedNet):
    """Originally VGG7 in the removed Models.py (used by the removed run.py).

    Unlike there, the error model is attached to the conv/linear layers so that
    the bit-error sweep works for this model too.
    """

    def __init__(self, num_classes=10, in_channels=3, input_size=32, scale_init=1e-3,
                 quantize_train=True, quantize_eval=True, name="VGG7"):
        super(BNN_VGG7Wide, self).__init__(quantize_train, quantize_eval, name)
        self.htanh = nn.Hardtanh()
        cin = in_channels
        for i, cout in enumerate(VGG7_WIDE_CHANNELS, 1):
            setattr(self, "conv%d" % i, self.qconv(cin, cout, kernel_size=3, padding=1, stride=1, layerNr=i))
            setattr(self, "bn%d" % i, nn.BatchNorm2d(cout))
            setattr(self, "qact%d" % i, self.qact())
            cin = cout
        self.fc1 = self.qlinear(cin * (input_size // 8) ** 2, 1024, layerNr=7)
        self.bn7 = nn.BatchNorm1d(1024)
        self.qact7 = self.qact()
        self.fc2 = self.qlinear(1024, num_classes, layerNr=8)
        self.scale = Scale(init_value=scale_init)

    def forward(self, x):
        # unlike BNN_VGG7, this model pools directly after the conv (before BN) in blocks 2, 4, 6
        for i in range(1, len(VGG7_WIDE_CHANNELS) + 1):
            x = getattr(self, "conv%d" % i)(x)
            if i in VGG7_POOL_AFTER:
                x = F.max_pool2d(x, 2)
            x = getattr(self, "bn%d" % i)(x)
            x = self.htanh(x)
            x = getattr(self, "qact%d" % i)(x)
        x = torch.flatten(x, 1)
        x = self.qact7(self.htanh(self.bn7(self.fc1(x))))
        x = self.fc2(x)
        return self.scale(x)


class BNN_FC(BinarizedNet):
    """3-layer fully connected BNN. Originally BNN_FASHION_FC in the removed
    Models.py (not used by any former script). The error model is attached to
    the linear layers (unlike there).
    """

    def __init__(self, num_classes=10, in_channels=1, input_size=28, scale_init=1e-3,
                 quantize_train=True, quantize_eval=True, name="BNN_FASHION_FC"):
        super(BNN_FC, self).__init__(quantize_train, quantize_eval, name)
        self.htanh = nn.Hardtanh()
        self.fcfc1 = self.qlinear(in_channels * input_size * input_size, 2048, layerNr=1)
        self.fcbn1 = nn.BatchNorm1d(2048)
        self.fcqact1 = self.qact()
        self.fcfc2 = self.qlinear(2048, 2048, layerNr=2)
        self.fcbn2 = nn.BatchNorm1d(2048)
        self.fcqact2 = self.qact()
        self.fcfc3 = self.qlinear(2048, num_classes, layerNr=3)
        self.scale = Scale(init_value=scale_init)

    def forward(self, x):
        x = torch.flatten(x, start_dim=1)
        x = self.fcqact1(self.htanh(self.fcbn1(self.fcfc1(x))))
        x = self.fcqact2(self.htanh(self.fcbn2(self.fcfc2(x))))
        x = self.fcfc3(x)
        return self.scale(x)


# --------------------------------------------------------------------------
# ResNet-18 (ImageNette 64x64)
# --------------------------------------------------------------------------
RESNET18_CHANNELS = (64, 128, 256, 512)


class QNN_ResNet18(UniformQuantizedNet):
    """CIFAR-style ResNet-18 (3x3 stem, no max-pool, 1x1 strided downsample convs).

    Originally QNN_ResNet18_Imagenette_64 in the removed
    run_resnet18_imagenette_quantized.py.
    `width` multiplies every channel count (default 1, as in the original).
    Layer names: stage s in {2,3,4,5} has convs conv<s>_1..conv<s>_4 / bn<s>_1..4;
    stages 3-5 have a projection shortcut down<s> / down<s>_bn.
    """

    def __init__(self, bits=4, num_classes=10, in_channels=3, input_size=64, width=1, scale_init=1e-3,
                 quantize_train=True, quantize_eval=True, name="QNN_ResNet18_Imagenette_64"):
        super(QNN_ResNet18, self).__init__(bits, quantize_train, quantize_eval, name)
        self.relu = nn.ReLU(inplace=True)
        ch = [width * c for c in RESNET18_CHANNELS]

        # stem
        self.conv1 = self.qconv(in_channels, ch[0], kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(ch[0])
        # stage 2 (identity shortcuts); creation order as in the former script
        for j in range(1, 5):
            setattr(self, "conv2_%d" % j, self.qconv(ch[0], ch[0], 3, 1, 1))
            setattr(self, "bn2_%d" % j, nn.BatchNorm2d(ch[0]))
        # stages 3..5 (first block downsamples)
        for s, (cin, cout) in zip((3, 4, 5), zip(ch[:-1], ch[1:])):
            setattr(self, "conv%d_1" % s, self.qconv(cin, cout, 3, 2, 1))
            setattr(self, "bn%d_1" % s, nn.BatchNorm2d(cout))
            setattr(self, "conv%d_2" % s, self.qconv(cout, cout, 3, 1, 1))
            setattr(self, "bn%d_2" % s, nn.BatchNorm2d(cout))
            setattr(self, "down%d" % s, self.qconv(cin, cout, 1, 2, 0))
            setattr(self, "down%d_bn" % s, nn.BatchNorm2d(cout))
            setattr(self, "conv%d_3" % s, self.qconv(cout, cout, 3, 1, 1))
            setattr(self, "bn%d_3" % s, nn.BatchNorm2d(cout))
            setattr(self, "conv%d_4" % s, self.qconv(cout, cout, 3, 1, 1))
            setattr(self, "bn%d_4" % s, nn.BatchNorm2d(cout))
        # head
        self.fc = self.qlinear(ch[-1], num_classes)
        self.scale = Scale(init_value=scale_init)

    def _block(self, x, s, first, shortcut):
        a, b = (1, 2) if first else (3, 4)
        r = x if shortcut is None else shortcut(x)
        x = self.relu(getattr(self, "bn%d_%d" % (s, a))(getattr(self, "conv%d_%d" % (s, a))(x)))
        x = getattr(self, "bn%d_%d" % (s, b))(getattr(self, "conv%d_%d" % (s, b))(x))
        return self.relu(x + r)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        for s in (2, 3, 4, 5):
            shortcut = None
            if s > 2:
                down, down_bn = getattr(self, "down%d" % s), getattr(self, "down%d_bn" % s)
                shortcut = lambda t, d=down, bn=down_bn: bn(d(t))  # noqa: E731
            x = self._block(x, s, True, shortcut)
            x = self._block(x, s, False, None)
        x = F.adaptive_avg_pool2d(x, 1)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return self.scale(x)


class _BNNBasicBlock(nn.Module):
    """Binarized basic block of BNN_ResNet18 (as BasicBlock in SPICE-Torch Models.py)."""

    def __init__(self, net, in_planes, planes, stride=1):
        super(_BNNBasicBlock, self).__init__()
        self.htanh = nn.Hardtanh()
        self.qact = net.qact()
        self.conv1 = net.qconv(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = net.qconv(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(net.qconv(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                                          nn.BatchNorm2d(planes))

    def forward(self, x):
        out = self.qact(self.htanh(self.bn1(self.conv1(x))))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.qact(self.htanh(out))


class BNN_ResNet18(BinarizedNet):
    """Binarized ResNet-18 for ImageNette 64x64, ported from SPICE-Torch (github.com/myay/SPICE-Torch,
    code/python/Models.py: ResNet(BasicBlock, [2, 2, 2, 2])).

    3x3 stem without max-pool, four stages of two basic blocks (64/128/256/512 channels, strides 1/2/2/2, 1x1
    strided projection shortcuts), all convolutions and the classifier without bias, {-1,+1} weights and
    activations (Hardtanh + sign) after every BatchNorm; a 2x2 max-pool before stage 4 and a global max-pool at the
    end (the 4x4 max-pool of the original at 64x64 input). Differences to SPICE-Torch: the bit-error model is
    attached to all binarized layers (the original passed error_model=None), the global pool is adaptive (other
    input sizes work), and the logits are scaled by a learnable Scale (as in all BNNs of this framework).
    """

    def __init__(self, num_classes=10, in_channels=3, input_size=64, num_blocks=(2, 2, 2, 2), scale_init=1e-3,
                 quantize_train=True, quantize_eval=True, name="BNN_ResNet18"):
        super(BNN_ResNet18, self).__init__(quantize_train, quantize_eval, name)
        self.htanh = nn.Hardtanh()
        self.qact0 = self.qact()
        self.conv1 = self.qconv(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        in_planes = 64
        for i, (planes, stride, n) in enumerate(zip(RESNET18_CHANNELS, (1, 2, 2, 2), num_blocks), 1):
            blocks = []
            for st in [stride] + [1] * (n - 1):
                blocks.append(_BNNBasicBlock(self, in_planes, planes, st))
                in_planes = planes
            setattr(self, "layer%d" % i, nn.Sequential(*blocks))
        self.linear = self.qlinear(in_planes, num_classes, bias=False)
        self.scale = Scale(init_value=scale_init)

    def forward(self, x):
        out = self.qact0(self.htanh(self.bn1(self.conv1(x))))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.max_pool2d(out, 2)
        out = self.layer4(out)
        out = F.adaptive_max_pool2d(out, 1)
        out = torch.flatten(out, 1)
        return self.scale(self.linear(out))


# --------------------------------------------------------------------------
# Reduced MobileNetV2 (CIFAR10)
# --------------------------------------------------------------------------
class QNN_MobileNetV2(UniformQuantizedNet):
    """Stem + 3 inverted-residual blocks + 1x1 head conv + FC.

    Originally QNN_MobileNetV2_CIFAR10 in the removed
    run_mobilenetv2_cifar10_quantized.py (head_width=1) and
    run_mobilenetv2_cifar10_quantized_more_neurons.py (head_width=4).
    `width` multiplies the body channels, `head_width` the 256-channel head.
    BatchNorm momentum is set to `bn_momentum` (0.01, as in the former scripts).
    """

    def __init__(self, bits=4, num_classes=10, in_channels=3, input_size=32, width=1, head_width=1,
                 bn_momentum=0.01, scale_init=1e-3, quantize_train=True, quantize_eval=True,
                 name="QNN_MobileNetV2_CIFAR10"):
        super(QNN_MobileNetV2, self).__init__(bits, quantize_train, quantize_eval, name)
        self.relu = nn.ReLU(inplace=True)
        c32, c64, c96, c192, c384 = [width * c for c in (32, 64, 96, 192, 384)]
        chead = head_width * 256

        # stem
        self.conv1 = self.qconv(in_channels, c32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(c32)
        # block 1 (t=1, c=32, residual)
        self.dw2 = self.qconv(c32, c32, kernel_size=3, stride=1, padding=1, groups=c32)
        self.bn2 = nn.BatchNorm2d(c32)
        self.pw2 = self.qconv(c32, c32, kernel_size=1, stride=1, padding=0)
        self.bn2p = nn.BatchNorm2d(c32)
        # block 2 (t=6, c=64, stride 2)
        self.pw3_1 = self.qconv(c32, c192, 1, 1, 0)
        self.bn3_1 = nn.BatchNorm2d(c192)
        self.dw3 = self.qconv(c192, c192, 3, 2, 1, groups=c192)
        self.bn3_2 = nn.BatchNorm2d(c192)
        self.pw3_2 = self.qconv(c192, c64, 1, 1, 0)
        self.bn3_3 = nn.BatchNorm2d(c64)
        # block 3 (t=6, c=96)
        self.pw4_1 = self.qconv(c64, c384, 1, 1, 0)
        self.bn4_1 = nn.BatchNorm2d(c384)
        self.dw4 = self.qconv(c384, c384, 3, 1, 1, groups=c384)
        self.bn4_2 = nn.BatchNorm2d(c384)
        self.pw4_2 = self.qconv(c384, c96, 1, 1, 0)
        self.bn4_3 = nn.BatchNorm2d(c96)
        # head
        self.conv5 = self.qconv(c96, chead, kernel_size=1, stride=1, padding=0)
        self.bn5 = nn.BatchNorm2d(chead)
        self.fc = self.qlinear(chead, num_classes)
        self.scale = Scale(init_value=scale_init)

        if bn_momentum is not None:
            self.set_bn_momentum(bn_momentum)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        # block 1 (residual)
        y = self.relu(self.bn2(self.dw2(x)))
        y = self.bn2p(self.pw2(y))
        x = x + y
        # block 2
        x = self.relu(self.bn3_1(self.pw3_1(x)))
        x = self.relu(self.bn3_2(self.dw3(x)))
        x = self.bn3_3(self.pw3_2(x))
        # block 3
        x = self.relu(self.bn4_1(self.pw4_1(x)))
        x = self.relu(self.bn4_2(self.dw4(x)))
        x = self.bn4_3(self.pw4_2(x))
        # head
        x = self.relu(self.bn5(self.conv5(x)))
        x = F.adaptive_avg_pool2d(x, 1)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return self.scale(x)


class _BNNInvertedResidual(nn.Module):
    """Binarized inverted-residual block of BNN_MobileNetV2: 1x1 expand -> 3x3 depthwise -> 1x1 project, each conv
    with {-1,+1} weights and {-1,+1} inputs (BatchNorm -> Hardtanh -> sign in front of every conv), followed by
    BatchNorm. The block output (linear bottleneck) and the shortcuts stay real-valued (Bi-Real-Net style):
    identity shortcut around the block when the shape is kept, and (dw_shortcut) around the depthwise conv."""

    def __init__(self, net, cin, cout, stride, expand, dw_shortcut=True):
        super(_BNNInvertedResidual, self).__init__()
        hidden = cin * expand
        self.expand, self.dw_shortcut = expand != 1, dw_shortcut and stride == 1
        self.residual = stride == 1 and cin == cout
        self.htanh = nn.Hardtanh()
        self.qact = net.qact()
        self.bn_in = nn.BatchNorm2d(cin)
        if self.expand:
            self.pw1 = net.qconv(cin, hidden, kernel_size=1, bias=False)
            self.bn1 = nn.BatchNorm2d(hidden)
        self.dw = net.qconv(hidden, hidden, kernel_size=3, stride=stride, padding=1, groups=hidden, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden)
        self.pw2 = net.qconv(hidden, cout, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(cout)

    def b(self, x):
        return self.qact(self.htanh(x))

    def forward(self, x):
        h = self.b(self.bn_in(x))
        if self.expand:
            h = self.bn1(self.pw1(h))
            h = self.b(h) if not self.dw_shortcut else h
        y = self.bn2(self.dw(self.b(h) if self.dw_shortcut or not self.expand else h))
        if self.dw_shortcut:
            y = y + h
        y = self.bn3(self.pw2(self.b(y)))
        return x + y if self.residual else y


# MobileNetV2 configuration (expansion t, channels c, blocks n, stride s); strides adapted to 64x64 inputs
MOBILENETV2_CFG = ((1, 16, 1, 1), (6, 24, 2, 1), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2),
                   (6, 320, 1, 1))


class BNN_MobileNetV2(BinarizedNet):
    """Binarized MobileNetV2 (full 17-block network) for Imagenette 64x64.

    Stem 3x3 conv (stride 1, the raw image as input, binary weights), 17 binarized inverted-residual blocks
    (_BNNInvertedResidual; total stride 8: 64x64 -> 8x8), 1x1 head conv, global average pool, binarized FC and a
    learnable output Scale. All conv / FC weights, including the first and the last layer, are {-1,+1} and are
    subject to the bit-error model; the inputs of all convs and of the FC (except the stem) are {-1,+1}. BatchNorm
    parameters, the real-valued shortcut additions and the pooling are fault-free. `width` multiplies all channels.
    """

    def __init__(self, num_classes=10, in_channels=3, input_size=64, width=1.0, dw_shortcut=True, head=1280,
                 scale_init=1e-3, quantize_train=True, quantize_eval=True, name="BNN_MobileNetV2"):
        super(BNN_MobileNetV2, self).__init__(quantize_train, quantize_eval, name)
        self.htanh = nn.Hardtanh()
        ch = lambda c: int(round(c * width))
        cin = ch(32)
        self.conv1 = self.qconv(in_channels, cin, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        blocks = []
        for t, c, n, s in MOBILENETV2_CFG:
            for i in range(n):
                blocks.append(_BNNInvertedResidual(self, cin, ch(c), s if i == 0 else 1, t, dw_shortcut))
                cin = ch(c)
        self.blocks = nn.Sequential(*blocks)
        chead = ch(head) if width > 1 else head
        self.bn_head_in = nn.BatchNorm2d(cin)
        self.qact_head = self.qact()
        self.conv_head = self.qconv(cin, chead, kernel_size=1, bias=False)
        self.bn_head = nn.BatchNorm2d(chead)
        self.qact_fc = self.qact()
        self.fc = self.qlinear(chead, num_classes, bias=False)
        self.scale = Scale(init_value=scale_init)

    def forward(self, x):
        x = self.bn1(self.conv1(x))
        x = self.blocks(x)
        x = self.bn_head(self.conv_head(self.qact_head(self.htanh(self.bn_head_in(x)))))
        x = F.adaptive_avg_pool2d(x, 1)
        x = torch.flatten(x, 1)
        return self.scale(self.fc(self.qact_fc(self.htanh(x))))


# --------------------------------------------------------------------------
# DS-CNN (keyword spotting, Speech Commands v2, 49 x 10 MFCC input)
# --------------------------------------------------------------------------
# (channels, number of depthwise-separable blocks, stride of the first conv, stride of the first block)
DSCNN_SIZES = {"L": (276, 5, (2, 1), (2, 2)),     # Hello Edge DS-CNN-L (Zhang et al., 2017)
               "S": (64, 4, (2, 2), (1, 1))}      # Hello Edge DS-CNN-S / MLPerf Tiny KWS reference


class BNN_DSCNN(BinarizedNet):
    """Binarized DS-CNN (Hello Edge, Zhang et al. 2017) for 12-class keyword spotting on 1 x 49 x 10 MFCCs.

    10x4 first conv, depthwise-separable blocks (3x3 depthwise + 1x1 pointwise conv, each followed by BatchNorm),
    global average pool, FC. All conv / FC weights, including the first and the last layer, are {-1,+1} with bit
    errors; every conv except the first and the FC see {-1,+1} inputs (BatchNorm -> Hardtanh -> sign). size 'L'
    (276 channels, 5 blocks, default) or 'S' (64 channels, 4 blocks, the MLPerf Tiny model); width multiplies the
    channels (the zoo default is width 2: 88 % vs 83 % at width 1 after 30 epochs). shortcut=True adds a real-valued
    identity shortcut around every depthwise and pointwise conv (Bi-Real-Net style); it lowered the accuracy here
    (80 % vs 83 %), so the plain DS-CNN is the default.
    """

    def __init__(self, num_classes=12, in_channels=1, input_size=49, size="L", width=1.0, shortcut=False,
                 scale_init=1e-3, quantize_train=True, quantize_eval=True, name=None):
        super(BNN_DSCNN, self).__init__(quantize_train, quantize_eval, name or "BNN_DSCNN_" + size)
        c, n, s0, s1 = DSCNN_SIZES[size]
        c = int(round(c * width))
        self.shortcut = shortcut
        self.htanh = nn.Hardtanh()
        self.sign = self.qact()
        self.conv1 = self.qconv(in_channels, c, kernel_size=(10, 4), stride=s0, padding=(5, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.dw = nn.ModuleList([self.qconv(c, c, 3, s1 if i == 0 else 1, 1, groups=c, bias=False)
                                 for i in range(n)])
        self.bn_dw = nn.ModuleList([nn.BatchNorm2d(c) for _ in range(n)])
        self.pw = nn.ModuleList([self.qconv(c, c, 1, bias=False) for _ in range(n)])
        self.bn_pw = nn.ModuleList([nn.BatchNorm2d(c) for _ in range(n)])
        self.fc = self.qlinear(c, num_classes, bias=False)
        self.scale = Scale(init_value=scale_init)

    def b(self, x):
        return self.sign(self.htanh(x))

    def forward(self, x):
        x = self.bn1(self.conv1(x))
        for dw, bdw, pw, bpw in zip(self.dw, self.bn_dw, self.pw, self.bn_pw):
            y = bdw(dw(self.b(x)))
            x = y + x if self.shortcut and y.shape == x.shape else y
            y = bpw(pw(self.b(x)))
            x = y + x if self.shortcut else y
        x = F.adaptive_avg_pool2d(x, 1)
        x = torch.flatten(x, 1)
        return self.scale(self.fc(self.b(x)))


class QNN_DSCNN(UniformQuantizedNet):
    """DS-CNN (Hello Edge) with `bits`-bit weights for 12-class keyword spotting on 1 x 49 x 10 MFCCs: 10x4 first
    conv, depthwise-separable blocks (3x3 depthwise + 1x1 pointwise, BatchNorm + ReLU after each), global average
    pool, FC. size 'L' (default) or 'S' (MLPerf Tiny)."""

    def __init__(self, bits=8, num_classes=12, in_channels=1, input_size=49, size="L", width=1.0, scale_init=1e-3,
                 quantize_train=True, quantize_eval=True, name=None):
        super(QNN_DSCNN, self).__init__(bits, quantize_train, quantize_eval, name or "QNN_DSCNN_" + size)
        c, n, s0, s1 = DSCNN_SIZES[size]
        c = int(round(c * width))
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = self.qconv(in_channels, c, kernel_size=(10, 4), stride=s0, padding=(5, 1))
        self.bn1 = nn.BatchNorm2d(c)
        self.dw = nn.ModuleList([self.qconv(c, c, 3, s1 if i == 0 else 1, 1, groups=c) for i in range(n)])
        self.bn_dw = nn.ModuleList([nn.BatchNorm2d(c) for _ in range(n)])
        self.pw = nn.ModuleList([self.qconv(c, c, 1) for _ in range(n)])
        self.bn_pw = nn.ModuleList([nn.BatchNorm2d(c) for _ in range(n)])
        self.fc = self.qlinear(c, num_classes)
        self.scale = Scale(init_value=scale_init)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        for dw, bdw, pw, bpw in zip(self.dw, self.bn_dw, self.pw, self.bn_pw):
            x = self.relu(bdw(dw(x)))
            x = self.relu(bpw(pw(x)))
        x = F.adaptive_avg_pool2d(x, 1)
        x = torch.flatten(x, 1)
        return self.scale(self.fc(x))


# --------------------------------------------------------------------------
# DeiT / ViT (ImageNet-1k, 224x224), pretrained timm weights
# --------------------------------------------------------------------------
def dequantize_codes(codes, ref, bits):
    """unsigned integer codes (0 .. 2^bits-1) of the framework quantizer -> weight values, using the per-tensor
    min/max of the floating-point reference tensor `ref` (the quantizer's own range)."""
    lo, hi = ref.min().detach(), ref.max().detach()
    return codes * ((hi - lo) / (2 ** bits - 1)) + lo


class _DequantMixin(object):
    """Value-preserving variant of QuantizedLinear / QuantizedConv2d for pretrained networks.

    The framework layers compute with the integer codes of the quantizer (unsigned codes without errors, signed
    codes after the error model's decode); networks trained from scratch with BatchNorm absorb that per-layer
    scale. A pretrained network without BatchNorm (ViT) needs the actual values, so here the codes - with bit
    flips injected by the same CUDA kernel (quantizationFI.bfi_8bit via the error model) - are mapped back through
    the tensor's min/max: standard per-tensor uniform affine quantization with faults in the stored codes.
    Without quantization (quantize_train/eval False) the layer is a plain float layer without errors.
    """
    dequant = True

    def _dq_params(self):
        bits = self.quantization.bits
        qw = quantize(self.weight, self.quantization)
        qb = quantize(self.bias, self.quantization)
        if self.error_model is not None:
            off = 2 ** (bits - 1)            # the error model returns signed codes (decode); shift back to unsigned
            qw = apply_error_model(qw, self.error_model) + off
            qb = apply_error_model(qb, self.error_model) + off
        return dequantize_codes(qw, self.weight, bits), dequantize_codes(qb, self.bias, bits)

    def _use_q(self):
        return check_quantization(self.quantize_train, self.quantize_eval, self.training)


class DequantLinear(_DequantMixin, QuantizedLinear):
    def forward(self, x):
        if not self._use_q():
            return F.linear(x, self.weight, self.bias)
        w, b = self._dq_params()
        return F.linear(x, w, b)


class DequantConv2d(_DequantMixin, QuantizedConv2d):
    def forward(self, x):
        if not self._use_q():
            w, b = self.weight, self.bias
        else:
            w, b = self._dq_params()
        return F.conv2d(x, w, b, self.stride, self.padding, self.dilation, self.groups)


class QNN_DeiT(UniformQuantizedNet):
    """Vision transformer (DeiT-Tiny by default: patch 16, width 192, depth 12, 3 heads, MLP ratio 4).

    Same computation as timm's `deit_tiny_patch16_224` (pre-norm blocks, fused qkv, GELU MLP, class token,
    LayerNorm eps 1e-6), built from value-preserving quantized layers (DequantConv2d / DequantLinear): the patch
    embedding, qkv / attention projection / fc1 / fc2 of every block and the head carry the quantization and the
    bit-error model (weights and biases, per-tensor min/max). LayerNorm, class token and position embedding stay
    in floating point without errors (as BatchNorm in the CNNs).
    All layers are direct children (flat names b<i>_qkv, b<i>_proj, b<i>_fc1, b<i>_fc2, b<i>_ln1, b<i>_ln2).
    `pretrained=True` loads the timm ImageNet-1k weights (needs `pip install timm` and network access once).
    Requires PyTorch >= 2.0 (scaled_dot_product_attention).
    """

    def __init__(self, bits=8, num_classes=1000, in_channels=3, input_size=224, patch=16, dim=192, depth=12,
                 heads=3, mlp_ratio=4, pretrained=False, timm_name="deit_tiny_patch16_224",
                 quantize_train=True, quantize_eval=True, name="QNN_DeiT_Tiny"):
        super(QNN_DeiT, self).__init__(bits, quantize_train, quantize_eval, name)
        self.depth, self.heads, self.dim = depth, heads, dim
        n_tok = (input_size // patch) ** 2 + 1
        self.patch = self.dqconv(in_channels, dim, kernel_size=patch, stride=patch, padding=0)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tok, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=1e-6)
        hid = int(dim * mlp_ratio)
        for i in range(depth):
            setattr(self, "b%d_ln1" % i, nn.LayerNorm(dim, eps=1e-6))
            setattr(self, "b%d_qkv" % i, self.dqlinear(dim, 3 * dim))
            setattr(self, "b%d_proj" % i, self.dqlinear(dim, dim))
            setattr(self, "b%d_ln2" % i, nn.LayerNorm(dim, eps=1e-6))
            setattr(self, "b%d_fc1" % i, self.dqlinear(dim, hid))
            setattr(self, "b%d_fc2" % i, self.dqlinear(hid, dim))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = self.dqlinear(dim, num_classes)
        if pretrained:
            import timm
            sd = timm.create_model(timm_name, pretrained=True, num_classes=num_classes).state_dict()
            self.load_state_dict(self.from_timm_state_dict(sd))

    def dqlinear(self, *args, **kwargs):
        return DequantLinear(*args, quantization=self.quantization, error_model=self.error_model,
                             quantize_train=self.q_train, quantize_eval=self.q_test, **kwargs)

    def dqconv(self, *args, **kwargs):
        return DequantConv2d(*args, quantization=self.quantization, error_model=self.error_model,
                             quantize_train=self.q_train, quantize_eval=self.q_test, **kwargs)

    def _attn(self, x, i):
        B, N, C = x.shape
        qkv = getattr(self, "b%d_qkv" % i)(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        return getattr(self, "b%d_proj" % i)(x.transpose(1, 2).reshape(B, N, C))

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        for i in range(self.depth):
            x = x + self._attn(getattr(self, "b%d_ln1" % i)(x), i)
            h = F.gelu(getattr(self, "b%d_fc1" % i)(getattr(self, "b%d_ln2" % i)(x)))
            x = x + getattr(self, "b%d_fc2" % i)(h)
        return self.head(self.norm(x)[:, 0])

    @staticmethod
    def from_timm_state_dict(sd):
        """timm VisionTransformer state_dict -> state_dict of this class."""
        out = {"cls_token": sd["cls_token"], "pos_embed": sd["pos_embed"],
               "patch.weight": sd["patch_embed.proj.weight"], "patch.bias": sd["patch_embed.proj.bias"],
               "norm.weight": sd["norm.weight"], "norm.bias": sd["norm.bias"],
               "head.weight": sd["head.weight"], "head.bias": sd["head.bias"]}
        names = {"norm1": "ln1", "attn.qkv": "qkv", "attn.proj": "proj", "norm2": "ln2", "mlp.fc1": "fc1",
                 "mlp.fc2": "fc2"}
        for k, v in sd.items():
            if k.startswith("blocks."):
                i, rest = k[len("blocks."):].split(".", 1)
                mod, w = rest.rsplit(".", 1)
                out["b%s_%s.%s" % (i, names[mod], w)] = v
        return out


# --------------------------------------------------------------------------
# Registry of model-dependent details
# --------------------------------------------------------------------------
def error_grid(divisor, count):
    """Bit-error rates [j/divisor for j in range(count)], as in the former scripts."""
    return [j / divisor for j in range(count)]


class ModelSpec(object):
    """Everything that depends on (architecture, kind)."""

    def __init__(self, cls, default_dataset, model_kwargs=None, default_bits=None, optimizer="adam",
                 hparams=None, error_rates=None, task="classification", scheduler="step", weight_decay=0.0,
                 clip_grad=None, train_samples=None, test_samples=None, num_workers=None):
        self.cls = cls
        self.default_dataset = default_dataset
        self.model_kwargs = dict(model_kwargs or {})
        self.default_bits = default_bits
        self.optimizer = optimizer          # "adam", "clippy" or "adamw"
        self.hparams = dict(hparams or {})  # recommended batch_size/epochs/lr/step_size/gamma
        self.error_rates = error_rates      # default bit-error sweep grid
        self.task = task                    # "classification" (run_master loop) or "lm" (llm.py)
        self.scheduler = scheduler          # "step" (StepLR(step_size, gamma)) or "cosine" (over all epochs)
        self.weight_decay = weight_decay
        self.clip_grad = clip_grad          # max gradient norm, None = no clipping
        self.train_samples = train_samples  # default random subset sizes (None = full split)
        self.test_samples = test_samples
        self.num_workers = num_workers      # default DataLoader workers (None = run_master default)


def _hp(batch_size, epochs, lr, step_size, gamma):
    return {"batch_size": batch_size, "epochs": epochs, "lr": lr, "step_size": step_size, "gamma": gamma}


MODEL_REGISTRY = {
    "vgg3": {
        BINARY: ModelSpec(BNN_VGG3, "FMNIST", optimizer="clippy",
                          hparams=_hp(256, 50, 0.001, 5, 0.5), error_rates=error_grid(100, 31)),
        QUANTIZED: ModelSpec(QNN_VGG3, "FMNIST", default_bits=4, optimizer="clippy",
                             hparams=_hp(256, 10, 0.0001, 5, 0.5), error_rates=error_grid(100, 31)),
    },
    "vgg7": {
        BINARY: ModelSpec(BNN_VGG7, "SVHN", optimizer="clippy", hparams=_hp(256, 100, 0.001, 10, 0.5),
                          error_rates=error_grid(200, 41)),
        QUANTIZED: ModelSpec(QNN_VGG7, "SVHN", default_bits=8, hparams=_hp(256, 50, 0.001, 5, 0.25),
                             error_rates=error_grid(2000, 41)),
    },
    "vgg7_wide": {
        # CapMin (Yayla et al., TCASAI 2025) schedule: 200 epochs, lr halved every 50 (5 epochs: 73.7 %)
        BINARY: ModelSpec(BNN_VGG7Wide, "CIFAR10", optimizer="clippy", hparams=_hp(256, 200, 0.001, 50, 0.5),
                          error_rates=error_grid(200, 41)),
    },
    "fc": {
        BINARY: ModelSpec(BNN_FC, "FMNIST", optimizer="clippy", hparams=_hp(256, 100, 0.001, 25, 0.5),
                          error_rates=error_grid(100, 31)),
    },
    "resnet18": {
        # BNN: SPICE-Torch settings (gen_models.sh: ResNet on IMAGENETTE, Clippy, bs 128, 300 epochs, lr 1e-3,
        # StepLR 50 / 0.5)
        BINARY: ModelSpec(BNN_ResNet18, "IMAGENETTE", optimizer="clippy", hparams=_hp(128, 300, 0.001, 50, 0.5),
                          error_rates=error_grid(1000, 41)),
        QUANTIZED: ModelSpec(QNN_ResNet18, "IMAGENETTE", default_bits=4, hparams=_hp(64, 50, 0.001, 10, 0.5),
                             error_rates=error_grid(2000, 41)),
    },
    "mobilenetv2": {
        # BNN: full MobileNetV2 at width 2 (width 1 reached ~54 % vs ~60 % after 30 epochs), ResNet-18 schedule
        BINARY: ModelSpec(BNN_MobileNetV2, "IMAGENETTE", optimizer="clippy", model_kwargs={"width": 2.0},
                          hparams=_hp(128, 200, 0.001, 50, 0.5),
                          error_rates=error_grid(1000, 41)),
        QUANTIZED: ModelSpec(QNN_MobileNetV2, "CIFAR10", default_bits=4, hparams=_hp(128, 100, 0.001, 10, 0.5),
                             error_rates=error_grid(16000, 61)),
    },
    "mobilenetv2_2x": {
        QUANTIZED: ModelSpec(QNN_MobileNetV2, "CIFAR10", default_bits=4,
                             model_kwargs={"head_width": 4, "name": "QNN_MobileNetV2_CIFAR10_2x"},
                             hparams=_hp(128, 100, 0.001, 10, 0.5), error_rates=error_grid(8000, 61)),
    },
    "dscnn": {
        # keyword spotting (Speech Commands v2, 12 classes), Hello Edge DS-CNN-L
        BINARY: ModelSpec(BNN_DSCNN, "SPEECHCOMMANDS", optimizer="clippy", model_kwargs={"width": 2.0},
                          hparams=_hp(256, 100, 0.001, 25, 0.5),
                          error_rates=error_grid(1000, 41)),
        QUANTIZED: ModelSpec(QNN_DSCNN, "SPEECHCOMMANDS", default_bits=8, hparams=_hp(256, 100, 0.001, 25, 0.5),
                             error_rates=error_grid(2000, 41)),
    },
    "deit_tiny": {
        # fine-tuning of the pretrained timm weights (not training from scratch): AdamW, cosine schedule,
        # weight decay 0.05, gradient clipping 1.0, 300 random training images per class on average (300k)
        QUANTIZED: ModelSpec(QNN_DeiT, "IMAGENET", default_bits=8, model_kwargs={"pretrained": True},
                             optimizer="adamw", hparams=_hp(128, 5, 1e-5, 1, 1.0), scheduler="cosine",
                             weight_decay=0.05, clip_grad=1.0, train_samples=300000, test_samples=10000,
                             num_workers=16, error_rates=error_grid(100000, 41)),
    },
    "qwen3_0.6b": {
        # pretrained Qwen/Qwen3-0.6B-Base, every linear layer and the (tied) embedding stored as per-row 8-bit
        # codes; evaluation only (perplexity on WikiText-2), see llm.py
        QUANTIZED: ModelSpec(None, "WIKITEXT2", default_bits=8, task="lm", hparams=_hp(1, 0, 0.0, 1, 1.0),
                             error_rates=[0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]),
    },
}

MODEL_NAMES = tuple(sorted(MODEL_REGISTRY))


def valid_combinations():
    """List of (model, kind) pairs that exist."""
    return [(m, k) for m in MODEL_NAMES for k in KINDS if k in MODEL_REGISTRY[m]]


def _combo_text():
    return ", ".join("{}/{}".format(m, k) for m, k in valid_combinations())


def get_spec(name, kind):
    """Return the ModelSpec for (name, kind) or raise ValueError listing valid options.

    name and kind are case-insensitive.
    """
    key = str(name).lower()
    if key not in MODEL_REGISTRY:
        raise ValueError("Unknown model {!r}. Valid models: {}".format(name, ", ".join(MODEL_NAMES)))
    kind = str(kind).lower()
    if kind not in KINDS:
        raise ValueError("Unknown type {!r}. Valid types: {}".format(kind, ", ".join(KINDS)))
    if kind not in MODEL_REGISTRY[key]:
        raise ValueError("Model {!r} has no {} variant. Valid model/type combinations: {}".format(
            name, kind, _combo_text()))
    return MODEL_REGISTRY[key][kind]


def resolve_bits(name, kind, bits):
    """Validate the bit width for (name, kind); returns the effective bit width (None for binary)."""
    spec = get_spec(name, kind)
    if str(kind).lower() == BINARY:
        if bits is not None:
            raise ValueError("--bits/bits is only valid for quantized models; {} is binary "
                             "(1 bit, {{-1,+1}}). Remove the bit width or use type 'quantized'.".format(name))
        return None
    if bits is None:
        bits = spec.default_bits
    if bits not in VALID_BITS:
        raise ValueError("Unsupported bit width {!r} for quantized {}. Valid bit widths: {}".format(
            bits, name, ", ".join(str(b) for b in VALID_BITS)))
    return bits


def get_model(name, kind, bits=None, num_classes=10, in_channels=None, input_size=None,
              quantize_train=True, quantize_eval=True, **overrides):
    """Build a network.

    name:  architecture (see MODEL_NAMES)
    kind:  'binary' or 'quantized'
    bits:  bit width for quantized models (default: the model's default_bits);
           must be None for binary models.
    num_classes / in_channels / input_size: dataset geometry; in_channels and
           input_size default to the class defaults (the model's default dataset).
    overrides: extra constructor kwargs (e.g. scale_init, width, head_width, name).
    """
    kind = str(kind).lower()
    spec = get_spec(name, kind)
    bits = resolve_bits(name, kind, bits)
    kwargs = dict(spec.model_kwargs)
    kwargs.update(num_classes=num_classes, quantize_train=quantize_train, quantize_eval=quantize_eval)
    if in_channels is not None:
        kwargs["in_channels"] = in_channels
    if input_size is not None:
        kwargs["input_size"] = input_size
    kwargs.update(overrides)
    if kind == QUANTIZED:
        kwargs["bits"] = bits
    if spec.task == "lm":
        import llm
        return llm.QNN_Qwen3(bits=bits, **{k: v for k, v in overrides.items()})
    return spec.cls(**kwargs)


def default_save_name(name, kind, bits=None):
    """Default checkpoint file name, unique per (model, type, bits), e.g. 'vgg7_quantized_8bit.pt'."""
    if bits is None:
        return "{}_{}.pt".format(str(name).lower(), str(kind).lower())
    return "{}_{}_{}bit.pt".format(str(name).lower(), str(kind).lower(), bits)
