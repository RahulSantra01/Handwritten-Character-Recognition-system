import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image

from src.model import CharacterCNN, CLASS_MAP

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "character_cnn.pth"

# EMNIST files are stored transposed; this transform corrects their orientation.
def correct_emnist_orientation(image):
    return image.transpose(Image.Transpose.TRANSPOSE).transpose(
        Image.Transpose.FLIP_LEFT_RIGHT
    )

def main():
    parser = argparse.ArgumentParser(description="Train the EMNIST character CNN")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    transform = transforms.Compose([
        transforms.Lambda(correct_emnist_orientation),
        transforms.ToTensor(),
    ])

    print("Loading EMNIST ByClass dataset (first run downloads it)...")
    train_set = datasets.EMNIST(
        root=str(DATA_DIR), split="byclass", train=True,
        download=True, transform=transform
    )
    test_set = datasets.EMNIST(
        root=str(DATA_DIR), split="byclass", train=False,
        download=True, transform=transform
    )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=0
    )
    test_loader = DataLoader(
        test_set, batch_size=args.batch_size, shuffle=False,
        num_workers=0
    )

    model = CharacterCNN(num_classes=len(CLASS_MAP)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"Loss: {total_loss / total:.4f} | "
            f"Training accuracy: {100 * correct / total:.2f}%"
        )

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images).argmax(1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    accuracy = 100 * correct / total
    print(f"Test accuracy: {accuracy:.2f}%")

    MODEL_DIR.mkdir(exist_ok=True)
    torch.save({
        "model_state_dict": model.cpu().state_dict(),
        "class_map": CLASS_MAP,
        "test_accuracy": accuracy,
    }, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
