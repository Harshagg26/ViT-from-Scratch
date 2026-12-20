# Vision Transformer from Scratch (CIFAR-10)

Implementation of *An Image is Worth 16x16 Words* (Dosovitskiy et al., 2020) in
PyTorch, with every component written by hand, compared against a ResNet
baseline of matching size under an identical training recipe.

## Results

| Model | Parameters | Best test accuracy |
|-------|-----------|--------------------|
| ViT (6 layers, dim 256, 8 heads, patch 4) | 4.77M | 84.09% |
| ViT + RandAugment & RandomErasing | 4.77M | 86.84% |
| ResNet (3 stages, widths 84/168/336) | 4.78M | 94.74% |

![comparison](results/comparison.png)

## Analysis

Trained from scratch on CIFAR-10, the ResNet beats the ViT by about 10 points
at equal parameter count. This matches the original paper's finding that ViTs
need large-scale pretraining to surpass CNNs: they lack the locality and
translation-equivariance biases that convolutions provide, so they must learn
these from data. The ViT reaches 98.8% training accuracy but only 84.1% test accuracy, so it
overfits heavily: with 50k images and no convolutional prior, it has the
capacity to memorize the training set but not enough data to learn good
spatial features.

## Ablation

Adding RandAugment and RandomErasing raises ViT test accuracy from 84.1% to
86.8% and shrinks the train-test gap from 14.7 to 1.8 points, suggesting that
much of the overfitting came from limited data diversity. The remaining
8-point gap to the ResNet suggests the missing convolutional prior still
matters at this data scale.

Caveats: the ResNet was trained with crop + flip only, and stronger
augmentation would likely help it too, so the remaining gap is not a strictly
controlled comparison. All results are from a single run (one seed).

## Implementation

- `model/patch_embed.py`: patch embedding (strided convolution)
- `model/embeddings.py`: class token and learned position embeddings
- `model/attention.py`: multi-head self-attention
- `model/transformer.py`: pre-norm encoder block (attention + MLP, residuals)
- `model/vit.py`: full ViT
- `model/resnet.py`: baseline CNN
- `train.py`: AdamW, 5-epoch warmup + cosine schedule, label smoothing 0.1,
  mixed precision, gradient clipping

## Training setup

100 epochs, batch size 128, lr 1e-3, weight decay 0.05, random crop + flip augmentation (the ablation adds RandAugment with 2 ops at
magnitude 9, and RandomErasing with p=0.25). Trained on a single laptop GPU (RTX 3050, 4 GB), about 50 s per
epoch for ViT and 68 s for ResNet.

## Reproduce

            pip install torch torchvision matplotlib tqdm numpy
    python train.py --model vit --epochs 100
    python train.py --model resnet --epochs 100
    python train.py --model vit --epochs 100 --strong_aug --tag vit_strongaug
    python plot.py
## Reference

Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image
Recognition at Scale", ICLR 2021. arXiv:2010.11929