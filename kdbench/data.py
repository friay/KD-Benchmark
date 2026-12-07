from pathlib import Path
import random

import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader


class Subset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_datasets(root):
    root = Path(root)
    normalize = transforms.Normalize((.5071, .4867, .4408), (.2675, .2565, .2761))
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize,
    ])
    eval_transform = transforms.Compose([transforms.ToTensor(), normalize])

    train = datasets.CIFAR100(root, train=True, transform=train_transform, download=False)
    val = datasets.CIFAR100(root, train=True, transform=eval_transform, download=False)
    test = datasets.CIFAR100(root, train=False, transform=eval_transform, download=False)
    rng = np.random.default_rng(2026)
    labels = np.asarray(train.targets)
    train_ids, val_ids = [], []

    for label in range(100):
        ids = rng.permutation(np.flatnonzero(labels == label))
        val_ids.extend(ids[:50])
        train_ids.extend(ids[50:])
    return Subset(train, sorted(train_ids)), Subset(val, sorted(val_ids)), test


def make_loaders(root, batch_size, workers, seed):
    train, val, test = make_datasets(root)

    def loader(dataset, training=False):
        return DataLoader(dataset, batch_size=batch_size, shuffle=training,
                          drop_last=training,
                          num_workers=workers,
                          pin_memory=torch.cuda.is_available(),
                          worker_init_fn=seed_worker,
                          generator=torch.Generator().manual_seed(seed))

    return loader(train, True), loader(val), loader(test)
