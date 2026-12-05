"""Datasets and data loaders for run_master.py.

Transforms (unchanged from the former run scripts):
  MNIST / FMNIST / KMNIST / SVHN : ToTensor() for train and test
  CIFAR10 / CIFAR100             : RandomCrop(32, 4) + RandomHorizontalFlip + Normalize(0.5) for
                                   train, Normalize(0.5) for test
  IMAGENETTE                     : Resize(size) + RandomHorizontalFlip + ImageNet Normalize for
                                   BOTH train and test.
                                   KNOWN ISSUE: the random flip on the test set makes every test
                                   pass (and every point of the bit-error sweep) see different
                                   images. Kept on purpose so results stay comparable with the
                                   former scripts; to be fixed separately.
  IMAGENET (ILSVRC2012, 1000 classes): <data_dir>/imagenet/{ILSVRC2012_img_train,ILSVRC2012_img_val}
                                   (class folders, e.g. a symlink). Train: RandomResizedCrop(224, bicubic) +
                                   flip; test: Resize(248, bicubic) + CenterCrop(224) (timm DeiT, crop 0.9);
                                   ImageNet Normalize. No automatic download.
  SPEECHCOMMANDS (keyword spotting): Speech Commands v2, 12 classes, 1 x 49 x 10 MFCCs; train: time shift +
                                   background noise; see kws.py (downloaded on first use, 2.4 GB).
  WIKITEXT2 (language model)     : WikiText-2 raw (Salesforce/wikitext on the Hugging Face hub, downloaded on
                                   first use); tokenized and cut into windows in llm.py, not here.
"""
import os

import torch
from torchvision import datasets, transforms

# name -> (in_channels, input_size, num_classes)
DATASET_INFO = {
    "MNIST": (1, 28, 10),
    "FMNIST": (1, 28, 10),
    "KMNIST": (1, 28, 10),
    "SVHN": (3, 32, 10),
    "CIFAR10": (3, 32, 10),
    "CIFAR100": (3, 32, 100),
    "IMAGENETTE": (3, 64, 10),
    "IMAGENET": (3, 224, 1000),
    "SPEECHCOMMANDS": (1, 49, 12),       # keyword spotting: 49 x 10 MFCCs (kws.py)
    "WIKITEXT2": (None, None, None),     # language modelling (llm.py), no image geometry
}
DATASET_NAMES = tuple(DATASET_INFO)

# accepted spellings -> canonical name
_ALIASES = {
    "FASHIONMNIST": "FMNIST", "FASHION": "FMNIST", "FMNIST": "FMNIST",
    "MNIST": "MNIST", "KMNIST": "KMNIST", "SVHN": "SVHN",
    "CIFAR10": "CIFAR10", "CIFAR-10": "CIFAR10", "CIFAR100": "CIFAR100", "CIFAR-100": "CIFAR100",
    "IMAGENETTE": "IMAGENETTE", "IMAGENETTE2": "IMAGENETTE",
    "IMAGENET": "IMAGENET", "IMAGENET1K": "IMAGENET", "IMAGENET-1K": "IMAGENET", "ILSVRC2012": "IMAGENET",
    "WIKITEXT2": "WIKITEXT2", "WIKITEXT-2": "WIKITEXT2",
    "SPEECHCOMMANDS": "SPEECHCOMMANDS", "SPEECH_COMMANDS": "SPEECHCOMMANDS", "KWS": "SPEECHCOMMANDS",
}

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def imagenet_transforms(size=224, crop_pct=0.9):
    """(train, test) transforms of the pretrained DeiT / ViT models (timm defaults, bicubic)."""
    bic = transforms.InterpolationMode.BICUBIC
    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    t_train = transforms.Compose([transforms.RandomResizedCrop(size, interpolation=bic),
                                  transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
    t_test = transforms.Compose([transforms.Resize(int(size / crop_pct), interpolation=bic),
                                 transforms.CenterCrop(size), transforms.ToTensor(), norm])
    return t_train, t_test


def canonical_dataset(name):
    key = str(name).upper()
    if key not in _ALIASES:
        raise ValueError("Unknown dataset {!r}. Valid datasets: {}".format(name, ", ".join(DATASET_NAMES)))
    return _ALIASES[key]


def dataset_geometry(name, image_size=None):
    """(in_channels, input_size, num_classes) of a dataset."""
    name = canonical_dataset(name)
    c, s, n = DATASET_INFO[name]
    if name == "IMAGENETTE" and image_size is not None:
        s = image_size
    return c, s, n


def get_datasets(name, data_dir="data", image_size=None, download=True):
    """Return (train_set, test_set) for a dataset."""
    name = canonical_dataset(name)
    plain = transforms.Compose([transforms.ToTensor()])

    if name == "MNIST":
        return (datasets.MNIST(data_dir, train=True, download=download, transform=plain),
                datasets.MNIST(data_dir, train=False, transform=plain))
    if name == "FMNIST":
        return (datasets.FashionMNIST(data_dir, train=True, download=download, transform=plain),
                datasets.FashionMNIST(data_dir, train=False, transform=plain))
    if name == "KMNIST":
        root = os.path.join(data_dir, "KMNIST")
        return (datasets.KMNIST(root, train=True, download=download, transform=plain),
                datasets.KMNIST(root, train=False, download=download, transform=plain))
    if name == "SVHN":
        root = os.path.join(data_dir, "SVHN")
        return (datasets.SVHN(root=root, split="train", download=download, transform=plain),
                datasets.SVHN(root=root, split="test", download=download, transform=plain))
    if name in ("CIFAR10", "CIFAR100"):
        norm = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        t_train = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                                      transforms.ToTensor(), norm])
        t_test = transforms.Compose([transforms.ToTensor(), norm])
        cls = datasets.CIFAR10 if name == "CIFAR10" else datasets.CIFAR100
        return (cls(data_dir, train=True, download=download, transform=t_train),
                cls(data_dir, train=False, transform=t_test))
    if name == "IMAGENETTE":
        size = image_size if image_size is not None else DATASET_INFO["IMAGENETTE"][1]
        t = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        root = os.path.join(data_dir, "imagenette2")
        for split in ("train", "val"):
            if not os.path.isdir(os.path.join(root, split)):
                raise IOError("ImageNette not found at {} (expected {}/train and {}/val; "
                              "no automatic download)".format(root, root, root))
        return (datasets.ImageFolder(os.path.join(root, "train"), transform=t),
                datasets.ImageFolder(os.path.join(root, "val"), transform=t))
    if name == "IMAGENET":
        root = os.path.join(data_dir, "imagenet")
        dirs = [os.path.join(root, d) for d in ("ILSVRC2012_img_train", "ILSVRC2012_img_val")]
        for d in dirs:
            if not os.path.isdir(d):
                raise IOError("ImageNet not found: expected class folders in {} (no automatic download)".format(d))
        t_train, t_test = imagenet_transforms(image_size or 224)
        return datasets.ImageFolder(dirs[0], transform=t_train), datasets.ImageFolder(dirs[1], transform=t_test)
    if name == "SPEECHCOMMANDS":
        from kws import get_kws_datasets
        return get_kws_datasets(data_dir)
    if name == "WIKITEXT2":
        raise ValueError("WIKITEXT2 is a language-modelling dataset; it is loaded by llm.py (models with task 'lm')")
    raise ValueError("Unknown dataset {!r}".format(name))


def random_subset(dataset, n, seed=0):
    """A fixed random subset of n samples (all if n is None or >= len(dataset)); same subset for every run."""
    if n is None or n >= len(dataset):
        return dataset
    idx = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:n].tolist()
    return torch.utils.data.Subset(dataset, idx)


def get_loaders(train_set, test_set, batch_size, test_batch_size, num_workers=1):
    """(train_loader, test_loader). The kernels need a GPU, so memory is always pinned.

    The test loader is shuffled too. That does not change the accuracy, but it
    consumes random numbers; it is kept so that a given --seed gives the same
    run as with the former scripts.
    """
    kwargs = {"num_workers": num_workers, "pin_memory": True, "shuffle": True}
    return (torch.utils.data.DataLoader(train_set, batch_size=batch_size, **kwargs),
            torch.utils.data.DataLoader(test_set, batch_size=test_batch_size, **kwargs))
