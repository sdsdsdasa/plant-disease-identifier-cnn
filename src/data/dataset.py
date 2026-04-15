"""PlantVillage dataset preparation."""

import os, yaml, torch
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True  

# custom torch Dataset ----------
class HFImageDataset(Dataset):
    def __init__(self, hf_ds, tfm=None):
        self.hf_ds = hf_ds
        self.tfm = tfm
    def __len__(self):
        return len(self.hf_ds)
    def __getitem__(self, idx):
        row = self.hf_ds[idx]
        img, label = row["image"], int(row["label"])
        if self.tfm:
            img = self.tfm(img)
        return img, label

def get_dataloaders(batch_size=64, seed=42, load_percent=5, 
                   train_split=0.70, val_split=0.15, test_split=0.15,
                   image_size=224, augmentations=None):

    
    # Data load ----------
    print("Loading Dataset...")
    ds = load_dataset("DScomp380/plant_village", split=f"train[:{load_percent}%]")
    print("Dataset loaded and total samples:", len(ds))
    
    # Class distribution analysis
    from collections import Counter
    labels = [int(row["label"]) for row in ds]
    class_counts = Counter(labels)
    print(f"Class distribution: {len(class_counts)} classes")
    print(f"Total samples: {len(labels)}")
    print(f"Min samples per class: {min(class_counts.values())}")
    print(f"Max samples per class: {max(class_counts.values())}")
    print(f"Mean samples per class: {sum(class_counts.values()) / len(class_counts):.1f}")
    
    # shuffle + split  ------
    n = len(ds)
    n_train = int(train_split * n)
    n_val = int(val_split * n)
    n_test = n - (n_train + n_val)
    ds = ds.shuffle(seed=seed)
    
    train_ds = ds.select(range(0, n_train))
    val_ds   = ds.select(range(n_train, n_train + n_val))
    test_ds  = ds.select(range(n_train + n_val, n))
    
    print(f"Split data-  Train:{len(train_ds)} | Val:{len(val_ds)} | Test:{len(test_ds)}")
    
    # transforms ----------
    if augmentations is None:
        augmentations = {"rotation": 30, "flip": True, "color_jitter": 0.3, "random_erase": 0.25}
    

    actual_augmentations = augmentations.copy()
    actual_augmentations["image_size"] = image_size
    
    # ImageNet normalization 
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    # build train transforms using config values
    train_tfms = [
        T.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        T.RandomRotation(augmentations.get("rotation", 30)),
    ]
    
    # Add flip if enabled
    if augmentations.get("flip", True):
        train_tfms.append(T.RandomHorizontalFlip())
    
    # Add jitter
    train_tfms.extend([
        T.ColorJitter(
            brightness=augmentations.get("color_jitter", 0.3),
            contrast=augmentations.get("color_jitter", 0.3),
            saturation=augmentations.get("color_jitter", 0.3)
        ),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std)
    ])
    
    # random erasing
    if augmentations.get("random_erase", 0.25) > 0:
        train_tfms.append(T.RandomErasing(p=augmentations.get("random_erase", 0.25)))
    
    base_tfms = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std)
    ])
    
    #  build datasets + loaders ----------
    train_torch = HFImageDataset(train_ds, T.Compose(train_tfms))
    val_torch   = HFImageDataset(val_ds, base_tfms)
    test_torch  = HFImageDataset(test_ds, base_tfms)
    
    generator = torch.Generator()
    generator.manual_seed(seed)
    
    train_loader = DataLoader(train_torch, batch_size=batch_size, shuffle=True,  
                              num_workers=0, generator=generator)
    val_loader   = DataLoader(val_torch,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_torch,  batch_size=batch_size, shuffle=False, num_workers=0)
    
    print("DataLoaders ready: ",
      f"train={len(train_loader.dataset)}",
      f"val={len(val_loader.dataset)}",
      f"test={len(test_loader.dataset)}")
    return train_loader, val_loader, test_loader, actual_augmentations


# Get a list of classes/labels
def get_class_list():
    ds = load_dataset("DScomp380/plant_village")
    class_names = ds["train"].features["label"].names
    return class_names


# Default config for local testing
if __name__ == "__main__":
    
    BATCH_SIZE = 64
    SEED = 42
    LOAD_PERCENT = 5
    
    print("Preparing data...")
    train_loader, val_loader, test_loader, actual_augmentations = get_dataloaders(
        batch_size=BATCH_SIZE,
        seed=SEED,
        load_percent=LOAD_PERCENT
    )
    
    # Sanity check ------
    xb, yb = next(iter(train_loader))
    print("Batch shape:", xb.shape, "| label sample:", yb[:10].tolist())
    
    #save config ----------
    os.makedirs("outputs", exist_ok=True)
    data_config = {
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "splits": {"train": len(train_loader.dataset), "val": len(val_loader.dataset), "test": len(test_loader.dataset)},
        "augmentations": actual_augmentations
    }
    with open("outputs/data_config.yaml", "w") as f:
        yaml.dump(data_config, f)
    print("Data config saved in outputs/data_config.yaml")
    print("Dataset is ready!")
