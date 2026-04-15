# ==== Core imports =======================================================
import os
import random
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

try:
    from clearml import Task
    CLEARML_AVAILABLE = True
except ImportError:
    CLEARML_AVAILABLE = False
    print("Warning: ClearML not available. Training will continue without experiment tracking.")


project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# Local imports
from src.data.dataset import get_dataloaders
from src.models.cnn_model import CNNModel

# ==== Run configuration ==================================================
CFG = {
    "model_name": "simple_cnn",
    "epochs": 20,
    "batch_size": 64,
    "lr": 1e-3,
    "seed": 42,
    "patience": 3,  
    "checkpoints_dir": "checkpoints",
    
    # Data configuration
    "data": {
        "load_percent": 100,
        "train_split": 0.70,
        "val_split": 0.15,
        "test_split": 0.15,
        "image_size": 224,
        "augmentations": {
            "rotation": 30,
            "flip": True,
            "color_jitter": 0.3,
            "random_erase": 0.25
        }
    },
}

# ==== ClearML Initialisation =============================================
task = None
if CLEARML_AVAILABLE:
    try:
        task = Task.init(
            project_name="Plant Disease CNN",
            task_name=f"Simple CNN Model",
            tags=["training", "simple_cnn", f"{CFG['data']['load_percent']}pct"],
            output_uri=True
        )
        task.connect(CFG)
    except Exception as e:
        print(f"Warning: ClearML initialization failed: {e}. Continuing without experiment tracking.")
        CLEARML_AVAILABLE = False
        task = None
 

# Remote execution 
#task.execute_remotely(
#    queue_name="gpu", 
#    exit_process=True
#)

# ==== Reproducibility ====================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(CFG["seed"])

# ==== Device & filesystem ===============================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Path(CFG["checkpoints_dir"]).mkdir(parents=True, exist_ok=True)

def log_config(cfg: dict):
    print("Config:")
    for k, v in cfg.items():
        print(f"  {k}: {v}")
    print(f"DEVICE: {DEVICE}")

log_config(CFG)

# ==== Load data ==========================================================
print("\nLoading data...")
train_loader, val_loader, test_loader, _ = get_dataloaders(
    batch_size=CFG["batch_size"],
    seed=CFG["seed"],
    **CFG["data"]
)

# ==== Initialize model ===================================================
print(f"\nInitializing model on {DEVICE}...")
input_shape = (3, CFG["data"]["image_size"], CFG["data"]["image_size"])
model = CNNModel(input_shape=input_shape, num_classes=39).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=CFG["lr"])

scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["epochs"])

untrained_path = os.path.join(CFG["checkpoints_dir"], "simple-cnn-untrained.pt")
torch.save(model.state_dict(), untrained_path)

# ==== Training loop ======================================================
best_val_acc = 0
epochs_no_improve = 0
history = {
    'train_loss': [],
    'train_acc': [],
    'val_loss': [],
    'val_acc': []
}

checkpoint_path = os.path.join(CFG["checkpoints_dir"], "best.pt")

print(f"\nStarting training for {CFG['epochs']} epochs...")
print(f"Early stopping patience: {CFG['patience']} epochs\n")

for epoch in range(1, CFG["epochs"] + 1):
    print(f"Epoch {epoch}/{CFG['epochs']}")
    
    # Training step
    train_metrics = model.training_step(train_loader, optimizer, criterion, DEVICE)
    
    # Validation step
    val_metrics = model.validation_step(val_loader, criterion, DEVICE)
    
    # Save metrics for plotting
    history['train_loss'].append(train_metrics['loss'])
    history['train_acc'].append(train_metrics['acc'])
    history['val_loss'].append(val_metrics['val_loss'])
    history['val_acc'].append(val_metrics['val_acc'])
    
    # Get current learning rate
    current_lr = optimizer.param_groups[0]['lr']
    
    # Log scalars to ClearML if available
    if task is not None:
        task.logger.report_scalar("Loss", "Train", float(train_metrics['loss']), iteration=epoch)
        task.logger.report_scalar("Loss", "Val", float(val_metrics['val_loss']), iteration=epoch)
        task.logger.report_scalar("Accuracy", "Train", float(train_metrics['acc']), iteration=epoch)
        task.logger.report_scalar("Accuracy", "Val", float(val_metrics['val_acc']), iteration=epoch)
        task.logger.report_scalar("Learning Rate", "LR", float(current_lr), iteration=epoch)
        task.logger.report_scalar("Best Metrics", "Best Val Accuracy", float(best_val_acc), iteration=epoch)
        task.logger.report_scalar("Training Status", "Epochs No Improve", float(epochs_no_improve), iteration=epoch)
        task.logger.flush()
    
    print(f"  Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['acc']*100:.2f}%")
    print(f"  Val Loss:   {val_metrics['val_loss']:.4f} | Val Acc:   {val_metrics['val_acc']*100:.2f}%")
    print(f"  LR: {current_lr:.6f} | Best Val Acc: {best_val_acc*100:.2f}%")
    
    scheduler.step()
    
    # Checkpoint best model and track early stopping
    if val_metrics['val_acc'] > best_val_acc:
        best_val_acc = val_metrics['val_acc']
        epochs_no_improve = 0
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_metrics['val_acc'],
            'history': history
        }, checkpoint_path)
        
        # Upload best model to ClearML if available
        if task is not None:
            try:
                task.upload_artifact("best_model_checkpoint", checkpoint_path)
            except Exception as e:
                print(f"  Warning: Failed to upload to ClearML: {e}")
        print(f"  -> Saved best model (val_acc: {val_metrics['val_acc']*100:.2f}%)")
    else:
        epochs_no_improve += 1
        print(f"  -> No improvement for {epochs_no_improve} epoch(s)")
        
        # Early stopping
        if epochs_no_improve >= CFG["patience"]:
            print(f"\nEarly stopping triggered after {epoch} epochs")
            print(f"Best validation accuracy: {best_val_acc*100:.2f}%")
            break

print(f"\nTraining complete!")
print(f"Best validation accuracy: {best_val_acc*100:.2f}%")
print(f"Model saved to: {checkpoint_path}")