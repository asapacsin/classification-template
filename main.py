#load data image
from xml.parsers.expat import model

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image
from torchvision import models

def load_data(data_path, batch_size=32):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),  # ResNet 推奨
        transforms.ToTensor()
    ])
    dataset = datasets.ImageFolder(root=data_path, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader

def get_data_split(data_path,batch_size=32):
    #split data into train val and test
    dataloader = load_data(data_path)
    train_size = int(0.7 * len(dataloader.dataset))
    val_size = int(0.15 * len(dataloader.dataset))
    test_size = len(dataloader.dataset) - train_size - val_size
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(dataloader.dataset, [train_size, val_size, test_size])
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader

#training pipeline
def train_epoch(model, train_loader, criterion, optimizer, device,scheduler):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for imgs, labels in train_loader:
        labels_tensor = torch.tensor(labels, dtype=torch.long)
        imgs, labels = imgs.to(device), labels_tensor.to(device)
        
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    avg_loss = total_loss / len(train_loader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy

def validate(model, val_loader, criterion, device):
    """Validate model performance"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    avg_loss = total_loss / len(val_loader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy

def train_model(model, train_loader, val_loader, criterion, optimizer, epochs=50, device='cpu', model_save_path='best_model.pth',scheduler=None):
    """Main training loop"""
    best_val_accuracy = 0.0
    
    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device,scheduler=scheduler)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        print(f"Epoch [{epoch+1}/{epochs}]")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            torch.save(model.state_dict(), model_save_path)
            print(f"  → Best model saved (Val Acc: {val_acc:.2f}%)")
    
    return model

def init_resnet50():
    #prepare for model
    resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    # Modify last layer for character classification (6 classes)
    num_classes = 6  # Chandler, Joey, Monica, Phoebe, Rachel, Ross
    resnet.fc = nn.Linear(resnet.fc.in_features, num_classes)    
    return resnet

def train_pipeline(train_loader, val_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    resnet = init_resnet50()
    resnet = resnet.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(resnet.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=50,eta_min=1e-6
    )
    train_model(resnet, train_loader, val_loader, criterion, optimizer, epochs=50, device=device,scheduler=scheduler)
    torch.cuda.empty_cache()

def test_case(test_loader,model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    model = model.to(device)
    total = 0
    correct = 0
    for imgs,labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        test_accuracy = 100 * correct / total
        print(f"Test Accuracy: {test_accuracy:.2f}%")
    torch.cuda.empty_cache()

data_path = "data/cuts"

train_loader, val_loader, test_loader = get_data_split(data_path, batch_size=32)

#load local model
resnet = init_resnet50()
state_dict = torch.load("best_model.pth")
resnet.load_state_dict(state_dict)
resnet.eval()
test_case(test_loader, resnet)




