"""The model: which network, how images enter it, how it is saved."""
import torch
import torchvision
from torch import nn
from torchvision import transforms as T

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic"]       # keep this order
MODELS = ["mobilenet_v3_small", "resnet18", "efficientnet_b0"]      # the only three allowed
IMAGE_SIZE = 224
TTA = True      # predict: average the probabilities of the photo and of its flipped copies (test-time augmentation)

# What every image goes through before entering the network (validation, test, app).
eval_transform = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def build_model(name, pretrained=True, last_block=True):
    """Return the network `name` with 5 outputs, one per class.
    last_block=False: only the new layer learns (feature extraction, strategy A of TP4).
    last_block=True: the last block of the backbone learns too (fine-tuning, strategy B of TP4)."""
    if name not in MODELS:
        raise ValueError(f"Choose one of {MODELS}")
    model = torchvision.models.get_model(name, weights="DEFAULT" if pretrained else None)

    # TO_DO 1 a) A new last layer: 5 outputs instead of the 1000 ImageNet classes. It starts from random weights.
    if name == "resnet18":
        # ResNet-18 has no dropout before its last layer: we add one, like the two other models (p = 0.2)
        model.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(model.fc.in_features, len(CLASSES)))
        last_layers = [model.layer4, model.fc]                     # layer4 = last block, as in TP4
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
        first = {"mobilenet_v3_small": 9, "efficientnet_b0": 6}[name]   # the last block starts where 14 x 14 becomes 7 x 7
        last_layers = [model.features[first:], model.classifier]

    # TO_DO 1 b) Freeze everything, then unfreeze what we want to train.
    #   100 photos per class is small, and our photos look like ImageNet photos: early layers (edges, textures)
    #   transfer as they are, only the last layers are specific to the old task (lecture 3).
    for p in model.parameters():
        p.requires_grad = False
    for layer in (last_layers if last_block else [new_layer(model)]):
        for p in layer.parameters():
            p.requires_grad = True
    return model


def new_layer(model):
    """The layer added in TO_DO 1. It starts from random weights, so train.py gives it a bigger learning rate."""
    return model.fc if isinstance(model, torchvision.models.ResNet) else model.classifier[-1]


@torch.no_grad()
def predict(model, images):
    """images: list of PIL images. Return a tensor (number of images, 5) of probabilities."""
    model.eval()

    # TO_DO 2 a) One batch: (number of images, 3, 224, 224), on the same device as the model.
    batch = torch.stack([eval_transform(image) for image in images])
    batch = batch.to(next(model.parameters()).device)

    # TO_DO 2 b) Logits -> probabilities with softmax (each row sums to 1).
    #   TTA: the photos are taken from above, so a flipped photo shows the same object. We average the
    #   probabilities of 3 views: the photo, flipped left-right (dim -1 = width), flipped upside down (dim -2 = height).
    views = [batch, batch.flip(-1), batch.flip(-2)] if TTA else [batch]
    probabilities = torch.stack([model(view).softmax(dim=1) for view in views]).mean(dim=0)
    return probabilities.cpu()


def save_model(model, name, path="model.pt"):
    torch.save({"name": name, "weights": model.state_dict()}, path)


def load_model(path="model.pt"):
    saved = torch.load(path, map_location="cpu")
    model = build_model(saved["name"], pretrained=False)
    model.load_state_dict(saved["weights"])
    return model.eval()
