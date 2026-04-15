import torch
import torch.nn as nn
from tqdm import tqdm

class CNNModel(nn.Module):
    """CNN for plant disease classification."""
    
    def __init__(self, input_shape=(3, 224, 224), num_classes=39):
        super().__init__()
        
        self.block1 = self._make_conv_block(3, 32)
        self.block2 = self._make_conv_block(32, 64)
        self.block3 = self._make_conv_block(64, 128)
        self.block4 = self._make_conv_block(128, 256)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout2d = nn.Dropout2d(0.25)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.fc1 = nn.Linear(256, 256)
        self.bn_fc = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, num_classes)
        
        self._init_weights()
    
    def _make_conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.block1(x)
        x = self.pool(x)
        
        x = self.block2(x)
        x = self.pool(x)
        x = self.dropout2d(x)
        
        x = self.block3(x)
        x = self.pool(x)
        
        x = self.block4(x)
        
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        
        x = self.fc1(x)
        x = self.bn_fc(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x
    
    def training_step(self, train_loader, optimizer, criterion, device):
        self.train()
        total_loss, total_acc, count = 0, 0, 0
        
        for imgs, labels in tqdm(train_loader, desc="Training", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = self(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * labels.size(0)
            total_acc += (outputs.argmax(1) == labels).sum().item()
            count += labels.size(0)
        
        return {
            "loss": total_loss / count,
            "acc": total_acc / count
        }
    
    def validation_step(self, val_loader, criterion, device):
        self.eval()
        total_loss, total_acc, count = 0, 0, 0
        
        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc="Validation", leave=False):
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = self(imgs)
                loss = criterion(outputs, labels)
                
                total_loss += loss.item() * labels.size(0)
                total_acc += (outputs.argmax(1) == labels).sum().item()
                count += labels.size(0)
        
        return {
            "val_loss": total_loss / count,
            "val_acc": total_acc / count
        }
    
    def test_step(self, test_loader, criterion, device):
        self.eval()
        total_loss, total_acc, count = 0, 0, 0
        
        with torch.no_grad():
            for imgs, labels in tqdm(test_loader, desc="Testing", leave=False):
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = self(imgs)
                loss = criterion(outputs, labels)
                
                total_loss += loss.item() * labels.size(0)
                total_acc += (outputs.argmax(1) == labels).sum().item()
                count += labels.size(0)
        
        return {
            "test_loss": total_loss / count,
            "test_acc": total_acc / count
        }
    
    def save(self, path):
        torch.save(self.state_dict(), path)
    
    def load(self, path, map_location="cpu"):
        self.load_state_dict(torch.load(path, map_location=map_location))
