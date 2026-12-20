import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

def get_loaders(batch_size=128, num_workers=2, strong_aug=False):
    aug = [transforms.RandomCrop(32, padding=4),
           transforms.RandomHorizontalFlip()]
    if strong_aug:
        aug.append(transforms.RandAugment(num_ops=2, magnitude=9))

    train_list = aug + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    if strong_aug:
        train_list.append(transforms.RandomErasing(p=0.25))
    train_tf = transforms.Compose(train_list)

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