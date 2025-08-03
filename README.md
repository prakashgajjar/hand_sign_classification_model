# 🤟 Sign Language Digit Prediction Model

This project is a simple neural network built with **PyTorch** that predicts hand signs for digits **(0–9)** using grayscale images.  
The model is trained on custom images organized in folders (`0`, `1`, ..., `9`) and can classify a new image into one of the 10 classes.

---



- The `data` folder contains subfolders for each digit label (`0`–`9`).
- Images should be **28x28 grayscale** or will be resized during preprocessing.

---

## ⚙️ **Requirements**

- Python 3.x
- PyTorch
- torchvision
- numpy, pandas, matplotlib (optional)

Install with:
```bash
pip install torch torchvision numpy pandas matplotlib
