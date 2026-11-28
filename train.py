"""Train MindReader's CNN on QuickDraw plus collected heart sketches."""
import argparse
import base64
import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

# Keep this order synchronized with LABELS in src/app.js.
CLASSES = [
    'cat', 'dog', 'heart', 'flower', 'butterfly', 'star', 'moon', 'car',
    'house', 'tree', 'apple', 'fish', 'umbrella', 'eyeglasses', 'ice cream',
]
QUICKDRAW_CLASSES = [name for name in CLASSES if name != 'heart']
BASE = 'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap'


class MindReaderCNN(nn.Module):
    def __init__(self, num_classes=15):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 3 * 3, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def load_heart_samples(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            "QuickDraw has no official 'heart' category. Collect heart sketches at "
            "collect-heart.html, upload heart_custom.json in Colab, and save it as "
            f"{path}. Aim for at least 500 varied drawings."
        )
    loaded = np.load(path)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        if 'images' not in loaded.files:
            raise ValueError(f"{path} must contain an 'images' array")
        images = loaded['images']
        loaded.close()
    else:
        images = loaded
    images = np.asarray(images)
    if images.ndim == 2 and images.shape[1] == 28 * 28:
        images = images.reshape(-1, 28, 28)
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError(f"Heart images must have shape [N, 28, 28], got {images.shape}")
    if len(images) < 20:
        raise ValueError(f"Only {len(images)} heart drawings found; collect at least 20 to make a test split (500+ recommended).")
    print(f"Using {len(images)} collected heart drawings")
    # QuickDraw .npy rows are flat (784 pixels); match that shape before class splits.
    return np.clip(images, 0, 255).astype(np.uint8).reshape(len(images), 28 * 28)


def get_data(data_dir, heart_data, per_class, seed):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    split_x = {name: [] for name in ('train', 'val', 'test')}
    split_y = {name: [] for name in ('train', 'val', 'test')}
    heart_images = load_heart_samples(heart_data)

    for label_id, label in enumerate(CLASSES):
        if label == 'heart':
            images = heart_images
        else:
            path = data_dir / (label.replace(' ', '_') + '.npy')
            if not path.exists():
                url = f"{BASE}/{urllib.parse.quote(label, safe='')}.npy"
                print(f"Downloading QuickDraw class: {label}")
                urllib.request.urlretrieve(url, path)
            images = np.load(path, mmap_mode='r')

        count = min(per_class, len(images))
        indices = rng.permutation(rng.choice(len(images), size=count, replace=False))
        train_end, val_end = int(count * 0.8), int(count * 0.9)
        partitions = {
            'train': indices[:train_end],
            'val': indices[train_end:val_end],
            'test': indices[val_end:],
        }
        for split, selected in partitions.items():
            split_x[split].append(np.asarray(images[selected], dtype=np.uint8).copy())
            split_y[split].append(np.full(len(selected), label_id, dtype=np.int64))

    result = {}
    for split in split_x:
        x = np.concatenate(split_x[split]).reshape(-1, 1, 28, 28).astype(np.float32) / 255.0
        y = np.concatenate(split_y[split])
        order = rng.permutation(len(y))
        result[split] = (torch.from_numpy(x[order]), torch.from_numpy(y[order]))
        print(f"{split}: {len(y):,} drawings")
    return result, len(heart_images)


def export_onnx(model, path):
    try:
        torch.onnx.export(
            model, torch.zeros(1, 1, 28, 28), path,
            input_names=['image'], output_names=['logits'],
            dynamic_axes={'image': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=17,
            dynamo=False, external_data=False,
        )
    except ModuleNotFoundError as exc:
        if exc.name == 'onnxscript':
            raise RuntimeError("ONNX export needs onnxscript; run `pip install onnxscript`, then rerun with --export-only.") from exc
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='data/quickdraw')
    parser.add_argument('--heart-data', default='data/heart_custom.npz')
    parser.add_argument('--output-dir', default='public/models')
    parser.add_argument('--per-class', type=int, default=10000)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--export-only', action='store_true', help='Export ONNX from the saved .pth without retraining')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if args.export_only:
        checkpoint_path = output_dir / 'mindreader.pth'
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Saved checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        model = MindReaderCNN(len(CLASSES))
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        metrics = checkpoint.get('metrics', {})
        if metrics:
            (output_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
        export_onnx(model, output_dir / 'mindreader.onnx')
        print(f"Exported ONNX from saved checkpoint in {output_dir}; no retraining was run.")
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    data, heart_sample_count = get_data(args.data_dir, args.heart_data, args.per_class, args.seed)
    train_x, train_y = data['train']
    counts = torch.bincount(train_y, minlength=len(CLASSES)).float()
    sample_weights = 1.0 / counts[train_y]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_y), replacement=True)
    loaders = {
        'train': DataLoader(TensorDataset(train_x, train_y), batch_size=args.batch_size,
                            sampler=sampler, num_workers=2, pin_memory=device.type == 'cuda'),
        'val': DataLoader(TensorDataset(*data['val']), batch_size=args.batch_size,
                          shuffle=False, num_workers=2, pin_memory=device.type == 'cuda'),
        'test': DataLoader(TensorDataset(*data['test']), batch_size=args.batch_size,
                           shuffle=False, num_workers=2, pin_memory=device.type == 'cuda'),
    }

    model = MindReaderCNN(len(CLASSES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    best_val = 0.0
    best_state = None

    for epoch in range(args.epochs):
        model.train()
        loss_sum = correct = seen = 0
        for x, y in loaders['train']:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        train_loss, train_acc = loss_sum / seen, correct / seen

        model.eval()
        loss_sum = correct = seen = 0
        with torch.no_grad():
            for x, y in loaders['val']:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss_sum += loss_fn(logits, y).item() * len(y)
                correct += (logits.argmax(1) == y).sum().item()
                seen += len(y)
        val_loss, val_acc = loss_sum / seen, correct / seen
        history.append({
            'epoch': epoch + 1, 'train_loss': train_loss, 'train_accuracy': train_acc,
            'val_loss': val_loss, 'val_accuracy': val_acc,
        })
        print(f"Epoch {epoch + 1:02d}/{args.epochs} | train acc {train_acc:.4f} loss {train_loss:.4f} | val acc {val_acc:.4f} loss {val_loss:.4f}")
        if val_acc > best_val:
            best_val = val_acc
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    total = correct = 0
    class_total = np.zeros(len(CLASSES), dtype=np.int64)
    class_correct = np.zeros(len(CLASSES), dtype=np.int64)
    with torch.no_grad():
        for x, y in loaders['test']:
            predictions = model(x.to(device)).argmax(1).cpu()
            correct += (predictions == y).sum().item()
            total += len(y)
            for class_id in range(len(CLASSES)):
                mask = y == class_id
                class_total[class_id] += mask.sum().item()
                class_correct[class_id] += ((predictions == y) & mask).sum().item()

    test_accuracy = correct / total
    per_class_accuracy = {
        name: float(class_correct[i] / class_total[i]) if class_total[i] else None
        for i, name in enumerate(CLASSES)
    }
    balanced_accuracy = float(np.mean([v for v in per_class_accuracy.values() if v is not None]))
    print(f"Test accuracy: {test_accuracy:.4f} ({correct}/{total})")
    print(f"Balanced test accuracy: {balanced_accuracy:.4f}")
    for name, accuracy in per_class_accuracy.items():
        print(f"  {name}: {accuracy:.4f}" if accuracy is not None else f"  {name}: no test samples")

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        'classes': CLASSES, 'quickdraw_classes': QUICKDRAW_CLASSES,
        'heart_training_samples': int(heart_sample_count), 'per_class_requested': args.per_class,
        'epochs': len(history), 'best_validation_accuracy': best_val,
        'test_accuracy': test_accuracy, 'balanced_test_accuracy': balanced_accuracy,
        'test_examples': total, 'per_class_accuracy': per_class_accuracy, 'history': history,
    }
    model = model.cpu().eval()
    torch.save({'state_dict': model.state_dict(), 'classes': CLASSES, 'metrics': metrics}, output_dir / 'mindreader.pth')
    (output_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    export_onnx(model, output_dir / 'mindreader.onnx')
    print(f"Saved .pth, .onnx and metrics.json in {output_dir}")


if __name__ == '__main__':
    main()
