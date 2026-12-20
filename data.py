import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

def get_loaders(batch_size=128, num_workers=2):
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    train = datasets.CIFAR10("./data", train=True, download=True, transform=train_tf)
    test = datasets.CIFAR10("./data", train=False, download=True, transform=test_tf)
    return (
        DataLoader(train, batch_size, shuffle=True, num_workers=num_workers, pin_memory=True),
        DataLoader(test, batch_size, shuffle=False, num_workers=num_workers, pin_memory=True),
    )