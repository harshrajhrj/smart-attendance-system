# Training face identification model using LFW dataset
import numpy as np
import cv2 as cv
from sklearn.model_selection import train_test_split

# Load pytorch modules
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.utils.data import TensorDataset, DataLoader, random_split
import torch.nn as nn
import torch.optim as optim
from early_stopping_pytorch import EarlyStopping

# Import model
from model import FaceRecognizer

# Import plotting libraries
import matplotlib.pyplot as plt

# Load hugging face libraries
from datasets import load_dataset, load_from_disk
import os




# =================================LOAD DATASET=================================
# Load dataset from cache if available
# cache_dir = os.path.expanduser("~/.cache/huggingface/datasets/IlhomRustamov___uzbek-faces-dataset-for-face-recognition")
# if os.path.exists(cache_dir):
#     ds = load_from_disk(cache_dir)["train"]
#     print("Dataset loaded from cache.")
# else:
# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("IlhomRustamov/Uzbek-faces-dataset-for-face-recognition", split='train') # Dataset loaded into ~/.cache/huggingface/datasets

# Set torch device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Convert dataset to PyTorch tensors
ds = ds.with_format('torch', device=device)

# Plot sample image
def plot_image(img_tensor: torch.Tensor):
    """
    Function to plot a single image tensor.
    """
    img_np = img_tensor.permute(1, 2, 0).cpu().numpy()  # Convert from (C, H, W) to (H, W, C)
    plt.imshow(img_np.astype(np.uint8))
    plt.axis('off')
    plt.show()
    
# Convert the first tensor in ds to a numpy image and display it
# img_tensor = ds[567]["image"]
# plot_image(img_tensor)




# =================================PREPROCESSING=================================
# Define a preprocessing transform: resize to 64x64 and normalize to [0, 1]
preprocess = transforms.Compose([
    transforms.Resize((128, 128)), # modified
    transforms.ToTensor(),  # Converts to float and scales to [0, 1]
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize to ImageNet standards
])

def preprocess_image(img_tensor: torch.Tensor):
    # Convert torch tensor (C, H, W) uint8 to PIL Image for transforms
    img_pil = transforms.ToPILImage()(img_tensor)
    img_processed = preprocess(img_pil)
    return img_processed

# Preprocess all images in the dataset and store them in a list
preprocessed_images = []
for i in range(len(ds)):
    img = ds[i]["image"]
    # Remove alpha channel if present
    if img.shape[0] == 4:
        img = img[:3, :, :]
    img_proc = preprocess_image(img)
    preprocessed_images.append(img_proc)

preprocessed_images = torch.stack(preprocessed_images)

images = preprocessed_images
# Warnings: To copy construct from a tensor, it is recommended to use sourceTensor.detach().clone() or 
# sourceTensor.detach().clone().requires_grad_(True), rather than torch.tensor(sourceTensor)
labels = ds[:]["label"].clone().to(device)
print(labels.shape)

# Split images and labels into train/test using sklearn's train_test_split for correct proportions

# X_train, X_test, y_train, y_test = train_test_split(
#     images, labels, test_size=0.2, random_state=42, stratify=labels.cpu()
# )

# Define split sizes
n_total = preprocessed_images.shape[0]
# n_train = y_train.shape[0]
n_train = int(0.8 * n_total)  # 80% of the dataset for training
n_test = n_total - n_train  # Remaining 20% for testing
n_val = int(0.1 * n_train)  # 10% of training set for validation
n_train_final = n_train - n_val

# Split images and labels
train_images = preprocessed_images[:n_train_final]
val_images = preprocessed_images[n_train_final:n_train]
test_images = preprocessed_images[n_train:n_train + n_test]

# train_labels = y_train[:n_train_final]
train_labels = labels[:n_train_final]
val_labels = labels[n_train_final:n_train]
test_labels = labels[n_train:n_train + n_test]

# Construct TensorDatasets
train_dataset = TensorDataset(train_images, train_labels)
val_dataset = TensorDataset(val_images, val_labels)
test_dataset = TensorDataset(test_images, test_labels)

# Construct DataLoaders
batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Training function
def train():

    model = FaceRecognizer(num_classes=len(ds.unique("label"))).to(device)

    print(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer=optimizer, step_size=5, gamma=0.1)
    early_stopping = EarlyStopping(patience=5, verbose=True)

    epochs = 10
    epoch_vs_loss = []
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.4f}")
        epoch_vs_loss.append(running_loss/len(train_loader))

        # Evaluate on validation set
        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                labels = labels.to(device)
                output = model(imgs)
                loss = criterion(output, labels)
                val_loss += loss.item()
            print(f"Validation Loss = {val_loss / len(val_loader):.4f}")

        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered")
            break
        
        scheduler.step()

    torch.save(model.state_dict(), 'face_recognizer.pth')

    return epoch_vs_loss

# Initiate training
epoch_vs_loss = train()

# Plot epoch vs loss
plt.plot(epoch_vs_loss)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Epoch vs Loss")
plt.show()
