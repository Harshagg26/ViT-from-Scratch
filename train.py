import argparse, csv, math, time
import torch
import torch.nn as nn
from data import get_loaders
from model.vit import ViT
from model.resnet import ResNet

def run(args):
    name = args.tag or args.model
    device = "cuda"
    train_loader, test_loader = get_loaders(args.batch_size, strong_aug=args.strong_aug)
    model = (ViT() if args.model =="vit" else ResNet()).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)

    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    best_acc = 0.0
    with open(f"results/{name}_log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "test_acc", "lr", "seconds"])

        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            loss_sum, correct, seen = 0.0, 0, 0
            for x, y in train_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(x)
                    loss = criterion(out, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                loss_sum += loss.item() * x.size(0)
                correct += (out.argmax(1) == y).sum().item()
                seen += x.size(0)

            model.eval()
            t_correct, t_seen = 0, 0
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for x, y in test_loader:
                    x, y = x.to(device), y.to(device)
                    t_correct += (model(x).argmax(1) == y).sum().item()
                    t_seen += x.size(0)

            test_acc = t_correct / t_seen
            row = [epoch, loss_sum / seen, correct / seen, test_acc,
                   optimizer.param_groups[0]["lr"], time.time() - t0]
            writer.writerow(row); f.flush()
            print(f"epoch {epoch:3d} | loss {row[1]:.3f} | train {row[2]:.3f} | "
                  f"test {test_acc:.3f} | {row[5]:.0f}s")

            if test_acc > best_acc:
                best_acc = test_acc
                torch.save(model.state_dict(), f"results/{name}_best.pt")

    print(f"Best test accuracy: {best_acc:.4f}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--model", choices=["vit", "resnet"], default="vit")
    p.add_argument("--strong_aug", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup_epochs", type=int, default=5)
    run(p.parse_args())