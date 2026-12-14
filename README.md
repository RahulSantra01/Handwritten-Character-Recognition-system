# Handwritten Digit and Character Recognition System

A Python project that trains a CNN on the **EMNIST ByClass** dataset (digits + uppercase/lowercase letters), then detects and recognizes characters in a scanned handwritten image.

## Requirements
- Python 3.10 or 3.11 recommended
- VS Code
- Internet connection for the first EMNIST dataset download

## 1. Open in VS Code
1. Extract this ZIP file.
2. In VS Code, select **File → Open Folder**.
3. Open the `Handwritten_Character_Recognition_VSCode` folder.
4. Open Terminal → New Terminal.

## 2. Create and activate a virtual environment

### Windows PowerShell
```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
```

## 3. Install packages
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Train the model
```powershell
python train.py
```
The first run downloads EMNIST ByClass automatically. Training can take time, especially on a CPU. The trained model is saved as `models/character_cnn.pth`.

## 5. Recognize characters in your own image
Place a clear scanned handwritten image in the project folder, for example `my_handwriting.png`, then run:
```powershell
python recognize.py --image my_handwriting.png
```
The result image with bounding boxes is saved in `outputs/recognized_output.png`, and the recognized text is printed in the terminal.

For best results:
- Use a clear, straight image with dark writing on a light background.
- Keep characters separated; touching letters may be treated as one segment.
- This is a character-by-character OCR demo, not a full handwriting cursive/word recognition engine.

## GitHub upload
1. Create a new empty repository on GitHub.
2. In VS Code terminal, run:
```powershell
git init
git add .
git commit -m "Initial handwritten character recognition project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```
Replace the URL with your own repository URL. Do not upload the `venv/`, downloaded dataset, or large model files. `.gitignore` is included.

## Project structure
```text
Handwritten_Character_Recognition_VSCode/
├── data/                  # EMNIST is downloaded here automatically
├── models/                # trained model is saved here
├── outputs/               # recognition output images
├── src/
│   ├── model.py
│   └── image_utils.py
├── train.py
├── recognize.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Important project note
The uploaded notebook generated synthetic OpenCV-font characters from the EMNIST label list; it did not load the actual EMNIST character images. This VS Code version instead trains on the actual EMNIST ByClass image dataset downloaded through `torchvision`.
