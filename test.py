import torch
from torchvision import transforms
from PIL import Image
from SignLanguage import Sign_language 

model = Sign_language()
model.load_state_dict(torch.load('SignLanguage.pth'))
model.eval()

transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.Grayscale(),   # if you want 1 channel (like MNIST)
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # Example: normalize to [-1, 1]
])

image = Image.open('./test/2.png')
image = transform(image).unsqueeze(0)

with torch.no_grad():
    output = model(image)
    _, predicted = torch.max(output, 1)
    print(f"Predicted Class: {predicted.item()}")