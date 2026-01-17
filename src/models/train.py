"""
Training Script for OphthalmoGuard AI
======================================

PyTorch Lightning training loop with W&B integration,
mixed precision, and comprehensive logging.
"""

import os
import yaml
import argparse
from pathlib import Path
from typing import Dict, Optional, Any

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
    RichProgressBar,
)
from pytorch_lightning.loggers import WandbLogger
import wandb

from src.models.architecture import OphthalmoGuardModel
from src.models.losses import MultiTaskLoss, FocalLoss
from src.data.dataset import create_dataloaders, FundusDataset
from src.data.augmentation import get_train_transforms, get_val_transforms

# Metrics
from torchmetrics import AUROC, Accuracy, F1Score, Recall, Precision
from torchmetrics.classification import MulticlassAUROC


class OphthalmoGuardLightning(pl.LightningModule):
    """
    PyTorch Lightning module for OphthalmoGuard AI.
    
    Handles training, validation, and optimization with
    multi-task learning and comprehensive metrics logging.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        
        self.save_hyperparameters(config)
        self.config = config
        
        # Model
        model_config = config.get("model", {})
        self.model = OphthalmoGuardModel(
            backbone_name=model_config.get("backbone", "efficientnet_b4"),
            pretrained=model_config.get("pretrained", True),
            num_classes=model_config.get("num_classes", {
                "dr": 5,
                "glaucoma": 2,
                "cataract": 4,
            }),
            dropout=model_config.get("dropout", 0.3),
            use_attention_pooling=model_config.get("use_attention_pooling", True),
        )
        
        # Loss
        loss_config = config.get("loss", {})
        self.criterion = MultiTaskLoss(
            task_weights={
                "dr": loss_config.get("dr", {}).get("weight", 0.5),
                "glaucoma": loss_config.get("glaucoma", {}).get("weight", 0.3),
                "cataract": loss_config.get("cataract", {}).get("weight", 0.2),
            },
            task_loss_types={
                "dr": loss_config.get("dr", {}).get("type", "focal"),
                "glaucoma": loss_config.get("glaucoma", {}).get("type", "bce"),
                "cataract": loss_config.get("cataract", {}).get("type", "cross_entropy"),
            },
            focal_gamma=loss_config.get("dr", {}).get("gamma", 2.0),
        )
        
        # Metrics for each task
        self._setup_metrics()
        
        # Track best validation scores
        self.best_val_auc = 0.0
    
    def _setup_metrics(self):
        """Initialize metrics for all tasks."""
        num_classes = self.config.get("model", {}).get("num_classes", {})
        
        # DR metrics (5-class)
        self.train_auc_dr = MulticlassAUROC(num_classes=num_classes.get("dr", 5))
        self.val_auc_dr = MulticlassAUROC(num_classes=num_classes.get("dr", 5))
        self.val_acc_dr = Accuracy(task="multiclass", num_classes=num_classes.get("dr", 5))
        
        # Glaucoma metrics (binary)
        self.train_auc_glaucoma = AUROC(task="binary")
        self.val_auc_glaucoma = AUROC(task="binary")
        self.val_recall_glaucoma = Recall(task="binary")  # Sensitivity
        
        # Cataract metrics (4-class)
        self.train_auc_cataract = MulticlassAUROC(num_classes=num_classes.get("cataract", 4))
        self.val_auc_cataract = MulticlassAUROC(num_classes=num_classes.get("cataract", 4))
    
    def forward(self, x):
        return self.model(x)
    
    def training_step(self, batch, batch_idx):
        images, labels = batch
        
        # Forward pass
        outputs = self.model(images)
        
        # Compute loss
        loss, task_losses = self.criterion(outputs, labels)
        
        # Log losses
        self.log("train/loss", loss, prog_bar=True, sync_dist=True)
        for task, task_loss in task_losses.items():
            self.log(f"train/loss_{task}", task_loss, sync_dist=True)
        
        # Update metrics
        self._update_train_metrics(outputs, labels)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        images, labels = batch
        
        # Forward pass
        outputs = self.model(images)
        
        # Compute loss
        loss, task_losses = self.criterion(outputs, labels)
        
        # Log losses
        self.log("val/loss", loss, prog_bar=True, sync_dist=True)
        for task, task_loss in task_losses.items():
            self.log(f"val/loss_{task}", task_loss, sync_dist=True)
        
        # Update metrics
        self._update_val_metrics(outputs, labels)
        
        return loss
    
    def _update_train_metrics(self, outputs, labels):
        """Update training metrics."""
        # DR
        if "dr" in outputs and "dr" in labels:
            probs = torch.softmax(outputs["dr"], dim=-1)
            self.train_auc_dr.update(probs, labels["dr"])
        
        # Glaucoma
        if "glaucoma" in outputs and "glaucoma" in labels:
            probs = torch.sigmoid(outputs["glaucoma"][:, 1] if outputs["glaucoma"].dim() > 1 else outputs["glaucoma"])
            self.train_auc_glaucoma.update(probs, labels["glaucoma"])
        
        # Cataract
        if "cataract" in outputs and "cataract" in labels:
            probs = torch.softmax(outputs["cataract"], dim=-1)
            self.train_auc_cataract.update(probs, labels["cataract"])
    
    def _update_val_metrics(self, outputs, labels):
        """Update validation metrics."""
        # DR
        if "dr" in outputs and "dr" in labels:
            probs = torch.softmax(outputs["dr"], dim=-1)
            preds = outputs["dr"].argmax(dim=-1)
            self.val_auc_dr.update(probs, labels["dr"])
            self.val_acc_dr.update(preds, labels["dr"])
        
        # Glaucoma
        if "glaucoma" in outputs and "glaucoma" in labels:
            probs = torch.sigmoid(outputs["glaucoma"][:, 1] if outputs["glaucoma"].dim() > 1 else outputs["glaucoma"])
            self.val_auc_glaucoma.update(probs, labels["glaucoma"])
            self.val_recall_glaucoma.update(probs, labels["glaucoma"])
        
        # Cataract
        if "cataract" in outputs and "cataract" in labels:
            probs = torch.softmax(outputs["cataract"], dim=-1)
            self.val_auc_cataract.update(probs, labels["cataract"])
    
    def on_train_epoch_end(self):
        """Log training metrics at epoch end."""
        self.log("train/auc_dr", self.train_auc_dr.compute(), sync_dist=True)
        self.log("train/auc_glaucoma", self.train_auc_glaucoma.compute(), sync_dist=True)
        self.log("train/auc_cataract", self.train_auc_cataract.compute(), sync_dist=True)
        
        # Reset metrics
        self.train_auc_dr.reset()
        self.train_auc_glaucoma.reset()
        self.train_auc_cataract.reset()
    
    def on_validation_epoch_end(self):
        """Log validation metrics at epoch end."""
        auc_dr = self.val_auc_dr.compute()
        auc_glaucoma = self.val_auc_glaucoma.compute()
        auc_cataract = self.val_auc_cataract.compute()
        acc_dr = self.val_acc_dr.compute()
        recall_glaucoma = self.val_recall_glaucoma.compute()
        
        self.log("val/auc_dr", auc_dr, prog_bar=True, sync_dist=True)
        self.log("val/auc_glaucoma", auc_glaucoma, sync_dist=True)
        self.log("val/auc_cataract", auc_cataract, sync_dist=True)
        self.log("val/acc_dr", acc_dr, sync_dist=True)
        self.log("val/sensitivity_glaucoma", recall_glaucoma, sync_dist=True)
        
        # Track best
        if auc_dr > self.best_val_auc:
            self.best_val_auc = auc_dr
        
        # Reset metrics
        self.val_auc_dr.reset()
        self.val_auc_glaucoma.reset()
        self.val_auc_cataract.reset()
        self.val_acc_dr.reset()
        self.val_recall_glaucoma.reset()
    
    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        training_config = self.config.get("training", {})
        
        # Optimizer
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=training_config.get("learning_rate", 1e-4),
            weight_decay=training_config.get("weight_decay", 1e-5),
        )
        
        # Scheduler
        scheduler_type = training_config.get("scheduler", "cosine")
        
        if scheduler_type == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=training_config.get("max_epochs", 50),
                eta_min=1e-7,
            )
        elif scheduler_type == "reduce_on_plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=5,
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                },
            }
        else:
            return optimizer
        
        # Add warmup
        warmup_epochs = training_config.get("warmup_epochs", 5)
        if warmup_epochs > 0:
            from torch.optim.lr_scheduler import LinearLR, SequentialLR
            
            warmup = LinearLR(
                optimizer,
                start_factor=0.1,
                total_iters=warmup_epochs,
            )
            scheduler = SequentialLR(
                optimizer,
                schedulers=[warmup, scheduler],
                milestones=[warmup_epochs],
            )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main training entry point."""
    parser = argparse.ArgumentParser(description="Train OphthalmoGuard AI")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_config.yaml",
        help="Path to training configuration file",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode (fast dev run)",
    )
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Initialize W&B
    logging_config = config.get("logging", {})
    wandb_logger = WandbLogger(
        project=logging_config.get("project", "ophthalmoguard-ai"),
        name=f"train_{Path(args.config).stem}",
        config=config,
    )
    
    # Create model
    model = OphthalmoGuardLightning(config)
    
    # Create dataloaders
    data_config = config.get("data", {})
    train_loader, val_loader = create_dataloaders(
        train_dir=data_config.get("train_path", "data/processed/train"),
        val_dir=data_config.get("val_path", "data/processed/val"),
        train_labels=data_config.get("train_labels", "data/processed/train_labels.csv"),
        val_labels=data_config.get("val_labels", "data/processed/val_labels.csv"),
        batch_size=data_config.get("batch_size", 16),
        num_workers=data_config.get("num_workers", 4),
        image_size=data_config.get("crop_size", 448),
        use_weighted_sampler=True,
        augmentation_config=config.get("augmentation", {}),
    )
    
    # Callbacks
    checkpoint_config = config.get("checkpoint", {})
    callbacks = [
        ModelCheckpoint(
            dirpath=logging_config.get("save_dir", "models/checkpoints"),
            filename="epoch{epoch:02d}-auc{val/auc_dr:.3f}",
            monitor=checkpoint_config.get("monitor", "val/auc_dr"),
            mode=checkpoint_config.get("mode", "max"),
            save_top_k=checkpoint_config.get("save_top_k", 3),
            save_last=checkpoint_config.get("save_last", True),
        ),
        EarlyStopping(
            monitor=config.get("early_stopping", {}).get("monitor", "val/loss"),
            patience=config.get("early_stopping", {}).get("patience", 10),
            mode=config.get("early_stopping", {}).get("mode", "min"),
        ),
        LearningRateMonitor(logging_interval="epoch"),
        RichProgressBar(),
    ]
    
    # Trainer
    training_config = config.get("training", {})
    hardware_config = config.get("hardware", {})
    
    trainer = pl.Trainer(
        max_epochs=training_config.get("max_epochs", 50),
        accelerator=hardware_config.get("accelerator", "auto"),
        devices=hardware_config.get("devices", 1),
        precision=training_config.get("precision", 16),
        accumulate_grad_batches=training_config.get("accumulate_grad_batches", 1),
        gradient_clip_val=training_config.get("gradient_clip_val", 1.0),
        callbacks=callbacks,
        logger=wandb_logger,
        log_every_n_steps=logging_config.get("log_every_n_steps", 50),
        fast_dev_run=args.debug,
        deterministic=True,
    )
    
    # Train
    trainer.fit(
        model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=args.resume,
    )
    
    # Log best results
    print(f"\nBest Validation AUC (DR): {model.best_val_auc:.4f}")
    
    wandb.finish()


if __name__ == "__main__":
    main()
