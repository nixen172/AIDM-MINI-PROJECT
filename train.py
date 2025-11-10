import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import cv2
import numpy as np
from tqdm import tqdm

# Fixed dataset class
class QuickWasteDataset(Dataset):
    def __init__(self, data_dir, mode='train'):
        self.data_dir = data_dir
        self.mode = mode
        self.images = []
        self.labels = []
        self.class_to_idx = {}
        self._load_data()
    
    def _load_data(self):
        base_dir = os.path.join(self.data_dir, 'train' if self.mode == 'train' else 'test')
        classes = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
        classes.sort()
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
        
        print(f"Loading {self.mode} data...")
        for class_name in classes:
            class_dir = os.path.join(base_dir, class_name)
            image_files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            # Use all images for training, limit for quick testing if needed
            for img_file in image_files[:300]:  # Limit to 300 images per class for speed
                self.images.append(os.path.join(class_dir, img_file))
                self.labels.append(self.class_to_idx[class_name])
            print(f"  {class_name}: {len([f for f in image_files[:300]])} images")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        try:
            # Read and process image
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (128, 128))  # Smaller for faster training
            
            # Convert to float32 (NOT double) and normalize
            image = image.astype(np.float32) / 255.0
            image = (image - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
            
            # Convert to tensor and ensure float32
            image = torch.from_numpy(image).permute(2, 0, 1).float()
            return image, label
            
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return dummy image
            dummy_image = torch.zeros(3, 128, 128).float()
            return dummy_image, label

# Quick training function
def quick_train():
    print("🚀 Starting Quick Training...")
    
    # Use smaller model - FIXED with new weights API
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 9)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    model = model.to(device)
    
    # Load data
    train_dataset = QuickWasteDataset('dataset/wastes', 'train')
    test_dataset = QuickWasteDataset('dataset/wastes', 'test')
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Quick training loop
    best_acc = 0
    for epoch in range(10):  # Only 10 epochs
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/10')
        for batch_idx, (images, labels) in enumerate(pbar):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            if batch_idx % 10 == 0:
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}', 
                    'Acc': f'{100.*correct/total:.2f}%'
                })
        
        # Quick validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        epoch_acc = 100 * correct / total
        print(f'Epoch {epoch+1}: Train Acc: {epoch_acc:.2f}%, Val Acc: {val_acc:.2f}%')
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'class_to_idx': train_dataset.class_to_idx,
                'accuracy': val_acc
            }, 'models/quick_model.pth')
            print(f'✅ Saved new best model with accuracy: {val_acc:.2f}%')
    
    print(f'🏆 Training completed! Best accuracy: {best_acc:.2f}%')

if __name__ == "__main__":
    quick_train()