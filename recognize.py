import argparse
from pathlib import Path

import cv2
import torch

from src.model import CharacterCNN, CLASS_MAP
from src.image_utils import prepare_document, find_character_boxes, normalize_character

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "character_cnn.pth"
OUTPUT_DIR = ROOT / "outputs"

def main():
    parser = argparse.ArgumentParser(description="Recognize characters in a handwritten image")
    parser.add_argument("--image", required=True, help="Path to input image")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run 'python train.py' first."
        )
    image_path = Path(args.image)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    class_map = checkpoint.get("class_map", CLASS_MAP)

    model = CharacterCNN(num_classes=len(class_map)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    binary = prepare_document(image)
    boxes = find_character_boxes(binary)
    if not boxes:
        print("No character components found. Try a clearer image.")
        return

    output = image.copy()
    recognized = []
    for x, y, w, h in boxes:
        roi = binary[y:y+h, x:x+w]
        normalized = normalize_character(roi)
        tensor = torch.from_numpy(normalized).float().unsqueeze(0).unsqueeze(0) / 255.0
        tensor = tensor.to(device)
        with torch.no_grad():
            prediction = model(tensor).argmax(1).item()
        character = class_map[prediction]
        recognized.append(character)
        cv2.rectangle(output, (x, y), (x+w, y+h), (0, 180, 0), 2)
        cv2.putText(
            output, character, (x, max(18, y-5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
        )

    text = "".join(recognized)
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = OUTPUT_DIR / "recognized_output.png"
    cv2.imwrite(str(output_path), output)
    print(f"Recognized characters (left to right): {text}")
    print(f"Annotated image saved to: {output_path}")
    cv2.imshow("Handwritten Character Recognition", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
