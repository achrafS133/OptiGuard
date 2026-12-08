import os
import sys
import torch
import pytorch_lightning as pl
import yaml
from pathlib import Path

# Set paths
sys.path.append(os.getcwd())
os.environ['WANDB_MODE'] = 'disabled'

from src.models.train import OphthalmoGuardLightning
from src.data.dataset import create_dataloaders

def verify():
    print("Verifying Training Setup...")
    
    # Load config
    config_path = 'configs/train_config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    # Override paths for local execution from root
    config['data']['train_path'] = 'data/processed/train'
    config['data']['val_path'] = 'data/processed/val'
    config['data']['train_labels'] = 'data/processed/train_labels.csv'
    config['data']['val_labels'] = 'data/processed/val_labels.csv'
    config['training']['max_epochs'] = 1
    config['hardware']['accelerator'] = 'cpu' # Force CPU for quick verify

    print("Initializing Model...")
    model = OphthalmoGuardLightning(config)
    
    print("Initializing Dataloaders...")
    train_loader, val_loader = create_dataloaders(
        train_dir=config['data']['train_path'],
        val_dir=config['data']['val_path'],
        train_labels=config['data']['train_labels'],
        val_labels=config['data']['val_labels'],
        batch_size=2,
        image_size=224 # Smaller for speed
    )
    
    print("Running 1 Batch Training Step...")
    batch = next(iter(train_loader))
    loss = model.training_step(batch, 0)
    print(f"Training Step Success. Loss: {loss}")
    
    print("Verification Complete!")

if __name__ == "__main__":
    verify()
