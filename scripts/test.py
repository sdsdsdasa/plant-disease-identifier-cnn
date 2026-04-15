# ==== Core imports =======================================================
import os
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torchvision
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_recall_fscore_support, precision_score, recall_score, f1_score
)
from clearml import Task, Logger
from datasets import load_dataset


project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# Local imports
from src.data.dataset import get_dataloaders, get_class_list
from src.models.cnn_model import CNNModel

# ==== Configuration ======================================================
CFG = {
    "model_name": "simple_cnn",
    "checkpoint_path": "checkpoints/best.pt",
    "batch_size": 32, #64
    "seed": 42,
    "outputs_dir": "outputs",
    
    "data": {
        "load_percent": 100,
        "train_split": 0.70,
        "val_split": 0.15,
        "test_split": 0.15,
        "image_size": 224,
        "augmentations": {
            "rotation": 15,
            "flip": True,
            "color_jitter": 0.15
        }
    },
}

# ==== ClearML Task ========================================
task = Task.init(
    project_name="Plant Disease CNN",
    task_name=f"Simple CNN Model",
    task_type=Task.TaskTypes.testing,
    tags=["testing", "simple_cnn", f"{CFG['data']['load_percent']}pct"],
    output_uri=True
)
task.connect(CFG)

# ==== Setup ==============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
Path(CFG["outputs_dir"]).mkdir(parents=True, exist_ok=True)

print(f"Testing configuration:")
print(f"  Model: {CFG['model_name']}")
print(f"  Load percent: {CFG['data']['load_percent']}%")
print(f"  Checkpoint: {CFG['checkpoint_path']}")
print(f"  Device: {DEVICE}\n")

# ==== Load data ==========================================================
print("Loading test dataset...")
_, _, test_loader, _ = get_dataloaders(
    batch_size=CFG["batch_size"],
    seed=CFG["seed"],
    **CFG["data"]
)

print(f"Test samples: {len(test_loader.dataset)}\n")

# ==== Load model =========================================================
print(f"Loading model from {CFG['checkpoint_path']}...")
if not os.path.exists(CFG["checkpoint_path"]):
    raise FileNotFoundError(f"Checkpoint not found: {CFG['checkpoint_path']}")

checkpoint = torch.load(CFG["checkpoint_path"], map_location=DEVICE)

# Initialize model
input_shape = (3, CFG["data"]["image_size"], CFG["data"]["image_size"])
model = CNNModel(input_shape=input_shape, num_classes=39).to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print(f"Model loaded. Best val acc during training: {checkpoint.get('val_acc', 'N/A'):.4f}\n")

# ==== Collect predictions ================================================
def collect_predictions(model, test_loader, device):
    """Collect all predictions and labels for evaluation."""
    all_preds = []
    all_labels = []
    all_probs = []
    
    criterion = nn.CrossEntropyLoss()
    total_loss = 0
    count = 0
    
    print("Collecting predictions...")
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            total_loss += loss.item() * labels.size(0)
            count += labels.size(0)
    
    test_loss = total_loss / count
    return np.array(all_labels), np.array(all_preds), np.array(all_probs), test_loss

y_true, y_pred, y_probs, test_loss = collect_predictions(model, test_loader, DEVICE)

# Debug: which classes are present in the test set?
unique_labels = sorted(set(y_true.tolist()))
print("Unique labels in test set:", unique_labels)
print("Number of unique labels in test set:", len(unique_labels))





# ==== Calculate metrics ==================================================
test_acc = accuracy_score(y_true, y_pred)

# Calculate macro and micro averages
precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)

precision_micro = precision_score(y_true, y_pred, average='micro', zero_division=0)
recall_micro = recall_score(y_true, y_pred, average='micro', zero_division=0)
f1_micro = f1_score(y_true, y_pred, average='micro', zero_division=0)

# Per-class metrics
class_report = classification_report(
    y_true, y_pred, 
    output_dict=True,
    zero_division=0
)

# Per-class precision, recall, f1
per_class_precision, per_class_recall, per_class_f1, per_class_support = precision_recall_fscore_support(
    y_true, y_pred, zero_division=0
)

print(f"\n{'='*50}")
print(f"Test Results:")
print(f"{'='*50}")
print(f"Test Loss:  {test_loss:.4f}")
print(f"Test Acc:   {test_acc*100:.2f}%")
print(f"\nMacro Averages:")
print(f"  Precision: {precision_macro:.4f} | Recall: {recall_macro:.4f} | F1: {f1_macro:.4f}")
print(f"\nMicro Averages:")
print(f"  Precision: {precision_micro:.4f} | Recall: {recall_micro:.4f} | F1: {f1_micro:.4f}")
print(f"{'='*50}\n")



# ====  Logging debug samples ===================================================

# # Helper function to show an image
def plot_PLANT_pic(img, true_label=None, predicted_label=None):
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE)
    std  = torch.tensor([0.229, 0.224, 0.225], device=DEVICE)
    img = torch.squeeze(img)          
    img = img * std[:, None, None] + mean[:, None, None]   # denormalize
    img = img.permute(1,2,0)
    npimg = img.cpu().numpy()
    npimg = np.clip(npimg, 0, 1)

    title_str = '' if true_label is None else 'LABEL: '+str(true_label)
    title_str += '' if predicted_label is None else ' \\ PREDICTED: '+str(predicted_label)

    plt.title(title_str, fontsize=8)
    plt.imshow(npimg)
    plt.axis("off")


# Helper function to show a batch of images
def plot_PLANT_batch(img_batch, nrows=8):
    # create grid of images, with given number of rows
    img_grid = torchvision.utils.make_grid(img_batch, nrow=nrows)
    img_grid = torch.permute(img_grid,[1,2,0])
    # the shape will be [3, 28*n_rows, 28*n_cols] where 3 stand for the RGB color channels 
    print(img_grid.shape) 
    # to make it work with plt.imshow, the channel dim must be the last
    img_grid = torch.permute(img_grid,[1,2,0])
    plt.title("Plant Images", fontsize=8)
    plt.imshow(img_grid.numpy())


logger = Logger.current_logger()

test_iter = iter(test_loader)
plt.figure(figsize=(14, 18)) 

for i in range(10):
    images, labels = next(test_iter)

    # pick first entry of random batch
    input_img = images[0].to(DEVICE)
    true_label = labels[0].to(DEVICE)

    with torch.no_grad():
        input_img = input_img.unsqueeze(0)   # shape becomes [1, 3, 224, 224]
        output = model(input_img)
        # match the class name with the class index
        predicted_idx = torch.argmax(output).item()
        predicted_name = get_class_list()[predicted_idx]
        true_idx = true_label.item()
        true_name = get_class_list()[true_idx]
        # in a grid of subplots of size 5 x 2, select the (i+1)-th subplot 
        plt.subplot(5,2,i+1)
        plot_PLANT_pic(input_img, true_name, predicted_name)
        
plt.tight_layout()

logger.report_matplotlib_figure(title="Debug Plant sample", series='.', report_image=True, figure=plt)
print("Debug Sample saved in clearML/Debug Samples")



# ==== Confusion Matrix ===================================================
print("Generating confusion matrix...")
cm = confusion_matrix(y_true, y_pred)

# Plot confusion matrix
plt.figure(figsize=(16, 14))
sns.heatmap(
    cm, 
    annot=True, 
    fmt='d', 
    cmap='Blues',
    cbar_kws={'label': 'Count'},
    xticklabels=range(39),
    yticklabels=range(39)
)
plt.title(f'Confusion Matrix - Test Set ({CFG["data"]["load_percent"]}% data)')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()

cm_path = os.path.join(CFG["outputs_dir"], "confusion_matrix.png")
plt.savefig(cm_path, dpi=150, bbox_inches='tight')
print(f"Confusion matrix saved to: {cm_path}")

# Upload confusion matrix to ClearML as artifact and image
task.upload_artifact("confusion_matrix", cm_path)
task.logger.report_image(
    title="Confusion Matrix",
    series="Test Set",
    iteration=0,
    local_path=cm_path
)

# ==== Top-K Accuracy =====================================================
def top_k_accuracy(y_true, y_probs, k=5):
    """Calculate top-k accuracy."""
    top_k_preds = np.argsort(y_probs, axis=1)[:, -k:]
    correct = 0
    for i, true_label in enumerate(y_true):
        if true_label in top_k_preds[i]:
            correct += 1
    return correct / len(y_true)

top3_acc = top_k_accuracy(y_true, y_probs, k=3)
top5_acc = top_k_accuracy(y_true, y_probs, k=5)

print(f"\nTop-K Accuracy:")
print(f"  Top-3: {top3_acc*100:.2f}%")
print(f"  Top-5: {top5_acc*100:.2f}%")

# ==== Save metrics =======================================================
metrics = {
    "test_loss": float(test_loss),
    "test_acc": float(test_acc),
    "top3_acc": float(top3_acc),
    "top5_acc": float(top5_acc),
    "macro_avg": {
        "precision": float(precision_macro),
        "recall": float(recall_macro),
        "f1": float(f1_macro)
    },
    "micro_avg": {
        "precision": float(precision_micro),
        "recall": float(recall_micro),
        "f1": float(f1_micro)
    },
    "num_samples": int(len(y_true)),
    "num_classes": 39,
    "per_class_metrics": class_report
}

metrics_path = os.path.join(CFG["outputs_dir"], "test_metrics.json")
with open(metrics_path, 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"\nMetrics saved to: {metrics_path}")

# ==== Log to ClearML =====================================================
# Log overall test metrics
task.logger.report_scalar(
    title="Test Metrics",
    series="Test Accuracy",
    value=test_acc,
    iteration=0
)

task.logger.report_scalar(
    title="Test Metrics",
    series="Test Loss",
    value=test_loss,
    iteration=0
)

task.logger.report_scalar(
    title="Test Metrics",
    series="Top-3 Accuracy",
    value=top3_acc,
    iteration=0
)

task.logger.report_scalar(
    title="Test Metrics",
    series="Top-5 Accuracy",
    value=top5_acc,
    iteration=0
)

# Log macro averages
task.logger.report_scalar(
    title="Macro Averages",
    series="Precision",
    value=precision_macro,
    iteration=0
)
task.logger.report_scalar(
    title="Macro Averages",
    series="Recall",
    value=recall_macro,
    iteration=0
)
task.logger.report_scalar(
    title="Macro Averages",
    series="F1-Score",
    value=f1_macro,
    iteration=0
)

# Log micro averages
task.logger.report_scalar(
    title="Micro Averages",
    series="Precision",
    value=precision_micro,
    iteration=0
)
task.logger.report_scalar(
    title="Micro Averages",
    series="Recall",
    value=recall_micro,
    iteration=0
)
task.logger.report_scalar(
    title="Micro Averages",
    series="F1-Score",
    value=f1_micro,
    iteration=0
)

# Log per-class metrics (precision, recall, f1)
for i in range(39):
    if str(i) in class_report:
        # F1-Score
        task.logger.report_scalar(
            title="Per-Class F1-Score",
            series=f"Class_{i}",
            value=per_class_f1[i],
            iteration=0
        )
        # Precision
        task.logger.report_scalar(
            title="Per-Class Precision",
            series=f"Class_{i}",
            value=per_class_precision[i],
            iteration=0
        )
        # Recall
        task.logger.report_scalar(
            title="Per-Class Recall",
            series=f"Class_{i}",
            value=per_class_recall[i],
            iteration=0
        )

# Upload metrics JSON
task.upload_artifact("test_metrics", metrics_path)

# Upload checkpoint reference
task.upload_artifact("model_checkpoint", CFG["checkpoint_path"])

# ==== Summary ============================================================
print(f"\n{'='*50}")
print("Testing Complete!")
print(f"{'='*50}")
print(f"Overall Test Accuracy: {test_acc*100:.2f}%")
print(f"Top-3 Accuracy: {top3_acc*100:.2f}%")
print(f"Top-5 Accuracy: {top5_acc*100:.2f}%")
print(f"\nArtifacts saved to: {CFG['outputs_dir']}/")
print(f"ClearML Task: {task.name}")
print(f"{'='*50}\n")

