"""Train the model and keep its best version in model.pt.    Run: python train.py"""
import csv
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from model import CLASSES, IMAGE_SIZE, TTA, build_model, eval_transform, load_model, new_layer, predict, save_model

# Your settings: change them, and write down what each change gives.
MODEL = "efficientnet_b0"           # mobilenet_v3_small | resnet18 | efficientnet_b0
EPOCHS = 15
BATCH_SIZE = 32
LEARNING_RATE = 1e-3                # the new layer: random weights, it must learn fast
OLD_LAYERS_LR = 1e-4                # the pretrained layers we unfreeze: 10 x slower, to keep what they learned (TP4)
LAST_BLOCK = True                  # True: train the last block + the new layer. False: only the new layer
AUGMENT = True                      # True: TO_DO 5 below. False: training images are not changed
NOTE = ""                           # optional: a few words on this run, saved in experiments.csv
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
LOG_FILE = Path("experiments.csv")  # one line per run: the About tab of the app shows this table

# TO_DO 5: data augmentation. With 100 images per class, this matters.
#   At every epoch each training photo is changed at random, so the model never sees exactly the same photo twice.
#   We only use changes that also happen in the test photos: taken from above, cropped, flipped, recoloured (CREDITS.md).
augmented_transform = T.Compose([
    T.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),     # a random part (60 to 100%) of the photo, resized to 224
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),                                # seen from above, an upside-down bottle is still a bottle
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),   # other lights, other colours
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),     # same as eval_transform
])
train_transform = augmented_transform if AUGMENT else eval_transform


def make_loaders(val_share=0.2, seed=2):
    """Keep 20% of each class for validation: images the model never trains on.
    That is only 100 images: a difference of 2 or 3 points between two trainings may be luck."""
    train_set = ImageFolder("data/train", transform=train_transform)
    val_set = ImageFolder("data/train", transform=eval_transform)
    assert train_set.classes == CLASSES, "data/train must contain exactly the 5 class folders"
    rng, train_ids, val_ids = random.Random(seed), [], []
    for c in range(len(CLASSES)):
        ids = [i for i, y in enumerate(train_set.targets) if y == c]
        rng.shuffle(ids)
        n = int(len(ids) * val_share)
        val_ids += ids[:n]
        train_ids += ids[n:]
    return (DataLoader(Subset(train_set, train_ids), BATCH_SIZE, shuffle=True),
            DataLoader(Subset(val_set, val_ids), BATCH_SIZE))


def freeze_bn_stats(model):
    """Frozen BatchNorm layers stay in eval mode: their running mean and variance no longer change (TP4, question 6)."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def train_one_epoch(model, loader, optimizer, loss_fn):
    """One pass over the training images. Return the average loss."""
    model.train()
    freeze_bn_stats(model)      # model.train() put every BatchNorm in training mode, even the frozen ones
    total = 0.0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 3: one training step.
        optimizer.zero_grad()               # reset the gradients of the previous step
        outputs = model(images)             # forward pass: logits, shape (batch, 5)
        loss = loss_fn(outputs, labels)     # cross-entropy (softmax is inside)
        loss.backward()                     # backpropagation: a gradient for every trainable weight
        optimizer.step()                    # update the weights

        total += loss.item() * len(images)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    """Return the accuracy on the loader, between 0 and 1."""
    model.eval()
    correct = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        # TO_DO 4: the predicted class is the one with the highest output (argmax over the 5 classes).
        correct += (model(images).argmax(dim=1) == labels).sum().item()

    return correct / len(loader.dataset)


def app_accuracy(val_loader):
    """Validation accuracy of model.pt computed like the app and the submission: with predict() of model.py,
    so with the flipped copies averaged when TTA = True."""
    model = load_model()
    photos = ImageFolder("data/train")      # the same photos, as PIL images
    ids = val_loader.dataset.indices
    correct = 0
    for k in range(0, len(ids), BATCH_SIZE):
        batch = [photos[i] for i in ids[k:k + BATCH_SIZE]]
        probabilities = predict(model, [image for image, _ in batch])
        correct += (probabilities.argmax(dim=1) == torch.tensor([label for _, label in batch])).sum().item()
    return correct / len(ids)


def log_run(best, best_app, minutes):
    """Add this run to experiments.csv: change one thing at a time, and the table shows which ideas worked."""
    new_file = not LOG_FILE.exists()
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["date", "model", "last_block", "augment", "tta", "epochs", "lr", "old_layers_lr",
                             "val_accuracy", "val_accuracy_app", "minutes", "note"])
        writer.writerow([time.strftime("%Y-%m-%d %H:%M"), MODEL, LAST_BLOCK, AUGMENT, TTA, EPOCHS, LEARNING_RATE,
                         OLD_LAYERS_LR, round(best, 3), round(best_app, 3), round(minutes, 1), NOTE])


def main():
    torch.manual_seed(0)
    first_start = time.time()
    train_loader, val_loader = make_loaders()
    model = build_model(MODEL, last_block=LAST_BLOCK).to(DEVICE)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"{MODEL} on {DEVICE}: {sum(p.numel() for p in trainable):,} parameters to train")

    # Two learning rates (lecture 3, TP4): fast for the new layer, slow for the pretrained layers we unfroze.
    new_ids = {id(p) for p in new_layer(model).parameters()}
    groups = [{"params": [p for p in trainable if id(p) in new_ids], "lr": LEARNING_RATE}]
    old = [p for p in trainable if id(p) not in new_ids]
    if old:
        groups.append({"params": old, "lr": OLD_LAYERS_LR})
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)   # big steps first, small at the end
    loss_fn = nn.CrossEntropyLoss()

    best = -1.0
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
        accuracy = evaluate(model, val_loader)
        scheduler.step()
        kept = ""
        if accuracy > best:
            best, kept = accuracy, "  <- saved"
            save_model(model, MODEL)
        print(f"epoch {epoch}/{EPOCHS}  loss {loss:.3f}  validation accuracy {accuracy:.1%}  ({time.time() - start:.0f} s){kept}")
    best_app = app_accuracy(val_loader)
    log_run(best, best_app, (time.time() - first_start) / 60)
    print(f"Best validation accuracy: {best:.1%}. In the app ({'with' if TTA else 'without'} TTA): {best_app:.1%}. "
          f"Saved in {LOG_FILE}. Now try it: streamlit run app.py")


if __name__ == "__main__":
    main()
