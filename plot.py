import csv
import matplotlib.pyplot as plt

def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) for r in rows] for k in rows[0]}

vit = load("results/vit_log.csv")
res = load("results/resnet_log.csv")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(vit["epoch"], vit["test_acc"], label="ViT (4.77M)")
ax[0].plot(res["epoch"], res["test_acc"], label="ResNet (4.78M)")
ax[0].set(xlabel="Epoch", ylabel="Test accuracy", title="Test accuracy")
ax[0].legend(); ax[0].grid(alpha=0.3)

ax[1].plot(vit["epoch"], vit["train_loss"], label="ViT")
ax[1].plot(res["epoch"], res["train_loss"], label="ResNet")
ax[1].set(xlabel="Epoch", ylabel="Train loss", title="Training loss")
ax[1].legend(); ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("results/comparison.png", dpi=150)
print(f"ViT best:    {max(vit['test_acc']):.4f}")
print(f"ResNet best: {max(res['test_acc']):.4f}")