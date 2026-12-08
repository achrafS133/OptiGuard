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
from src.data.task_labels import resolve_active_tasks, normalize_task_weights
from src.utils.paths import resolve_from_root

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
        data_config = config.get("data", {})
        train_labels_path = resolve_from_root(
            data_config.get("train_labels", "data/processed/train_labels.csv")
        )
        self.active_tasks = resolve_active_tasks(config, train_labels_path)
        config["active_tasks"] = self.active_tasks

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
        raw_weights = {
            "dr": loss_config.get("dr", {}).get("weight", 0.5),
            "glaucoma": loss_config.get("glaucoma", {}).get("weight", 0.3),
            "cataract": loss_config.get("cataract", {}).get("weight", 0.2),
        }
        task_weights = normalize_task_weights(raw_weights, self.active_tasks)
        self.criterion = MultiTaskLoss(
            task_weights=task_weights,
            task_loss_types={
                "dr": loss_config.get("dr", {}).get("type", "focal"),
                "glaucoma": loss_config.get("glaucoma", {}).get("type", "bce"),
                "cataract": loss_config.get("cataract", {}).get("type", "cross_entropy"),
            },
            focal_gamma=loss_config.get("dr", {}).get("gamma", 2.0),
            active_tasks=self.active_tasks,
        )
        
        # Metrics for each task
        self._setup_metrics()
        
        # Track best validation scores
        self.best_val_auc = 0.0
    
    def _setup_metrics(self):
        """Initialize metrics for active tasks."""
        num_classes = self.config.get("model", {}).get("num_classes", {})

        self.train_auc_dr = None
        self.val_auc_dr = None
        self.val_acc_dr = None
        self.train_auc_glaucoma = None
        self.val_auc_glaucoma = None
        self.val_recall_glaucoma = None
        self.train_auc_cataract = None
        self.val_auc_cataract = None

        if "dr" in self.active_tasks:
            self.train_auc_dr = MulticlassAUROC(num_classes=num_classes.get("dr", 5))
            self.val_auc_dr = MulticlassAUROC(num_classes=num_classes.get("dr", 5))
            self.val_acc_dr = Accuracy(task="multiclass", num_classes=num_classes.get("dr", 5))

        if "glaucoma" in self.active_tasks:
            self.train_auc_glaucoma = AUROC(task="binary")
            self.val_auc_glaucoma = AUROC(task="binary")
            self.val_recall_glaucoma = Recall(task="binary")

        if "cataract" in self.active_tasks:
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
        if "dr" in labels and self.train_auc_dr is not None:
            probs = torch.softmax(outputs["dr"], dim=-1)
            self.train_auc_dr.update(probs, labels["dr"])

        if "glaucoma" in labels and self.train_auc_glaucoma is not None:
            glaucoma_logits = outputs["glaucoma"]
            if glaucoma_logits.dim() > 1 and glaucoma_logits.size(-1) == 1:
                probs = torch.sigmoid(glaucoma_logits.view(-1))
            else:
                probs = torch.softmax(glaucoma_logits, dim=-1)[:, 1]
            self.train_auc_glaucoma.update(probs, labels["glaucoma"])

        if "cataract" in labels and self.train_auc_cataract is not None:
            probs = torch.softmax(outputs["cataract"], dim=-1)
            self.train_auc_cataract.update(probs, labels["cataract"])
    
    def _update_val_metrics(self, outputs, labels):
        """Update validation metrics."""
        if "dr" in labels and self.val_auc_dr is not None:
            probs = torch.softmax(outputs["dr"], dim=-1)
            preds = outputs["dr"].argmax(dim=-1)
            self.val_auc_dr.update(probs, labels["dr"])
            self.val_acc_dr.update(preds, labels["dr"])

        if "glaucoma" in labels and self.val_auc_glaucoma is not None:
            glaucoma_logits = outputs["glaucoma"]
            if glaucoma_logits.dim() > 1 and glaucoma_logits.size(-1) == 1:
                probs = torch.sigmoid(glaucoma_logits.view(-1))
            else:
                probs = torch.softmax(glaucoma_logits, dim=-1)[:, 1]
            self.val_auc_glaucoma.update(probs, labels["glaucoma"])
            self.val_recall_glaucoma.update(probs, labels["glaucoma"])

        if "cataract" in labels and self.val_auc_cataract is not None:
            probs = torch.softmax(outputs["cataract"], dim=-1)
            self.val_auc_cataract.update(probs, labels["cataract"])
    
    def on_train_epoch_end(self):
        """Log training metrics at epoch end."""
        if self.train_auc_dr is not None:
            self.log("train/auc_dr", self.train_auc_dr.compute(), sync_dist=True)
            self.train_auc_dr.reset()
        if self.train_auc_glaucoma is not None:
            self.log("train/auc_glaucoma", self.train_auc_glaucoma.compute(), sync_dist=True)
            self.train_auc_glaucoma.reset()
        if self.train_auc_cataract is not None:
            self.log("train/auc_cataract", self.train_auc_cataract.compute(), sync_dist=True)
            self.train_auc_cataract.reset()
    
    def on_validation_epoch_end(self):
        """Log validation metrics at epoch end."""
        if self.val_auc_dr is not None:
            auc_dr = self.val_auc_dr.compute()
            acc_dr = self.val_acc_dr.compute()
            self.log("val/auc_dr", auc_dr, prog_bar=True, sync_dist=True)
            self.log("val/acc_dr", acc_dr, sync_dist=True)
            if auc_dr > self.best_val_auc:
                self.best_val_auc = auc_dr
            self.val_auc_dr.reset()
            self.val_acc_dr.reset()

        if self.val_auc_glaucoma is not None:
            self.log("val/auc_glaucoma", self.val_auc_glaucoma.compute(), sync_dist=True)
            self.log(
                "val/sensitivity_glaucoma",
                self.val_recall_glaucoma.compute(),
                sync_dist=True,
            )
            self.val_auc_glaucoma.reset()
            self.val_recall_glaucoma.reset()

        if self.val_auc_cataract is not None:
            self.log("val/auc_cataract", self.val_auc_cataract.compute(), sync_dist=True)
            self.val_auc_cataract.reset()
    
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


def resolve_trainer_precision(training_config: Dict[str, Any]) -> int | str:
    """Apply config precision on CUDA; fall back to FP32 when CUDA is unavailable."""
    configured = training_config.get("precision", "16-mixed")
    if not torch.cuda.is_available():
        return 32
    if configured in (16, "16", "16-mixed"):
        return "16-mixed"
    if configured in ("bf16", "bf16-mixed", "bf16-true"):
        return "bf16-mixed"
    if configured in (32, "32", "32-true"):
        return 32
    return str(configured)


def resolve_trainer_hardware(hardware_config: Dict[str, Any]) -> tuple[str, int]:
    """Map config accelerator settings to Lightning accelerator + device count."""
    requested = str(hardware_config.get("accelerator", "auto")).lower()
    devices = int(hardware_config.get("devices", 1))

    if torch.cuda.is_available():
        if requested in {"auto", "gpu", "cuda"}:
            return "gpu", devices
        return requested, devices

    if requested in {"gpu", "cuda"}:
        print("WARNING: GPU requested in config but CUDA is not available — using CPU.")
    return "cpu", 1


def log_training_device(
    hardware_config: Dict[str, Any],
    data_config: Dict[str, Any],
    precision: int | str,
) -> None:
    """Print resolved device and loader settings."""
    accelerator, devices = resolve_trainer_hardware(hardware_config)
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"CUDA: {device_name} ({vram_gb:.1f} GB VRAM)")
    else:
        print("CUDA: not available — training on CPU")

    pin_memory = bool(data_config.get("pin_memory", False)) and torch.cuda.is_available()
    print(
        "Training setup: "
        f"accelerator={accelerator}, devices={devices}, precision={precision}, "
        f"batch_size={data_config.get('batch_size')}, crop_size={data_config.get('crop_size')}, "
        f"num_workers={data_config.get('num_workers')}, pin_memory={pin_memory}"
    )


def warn_if_cpu_only_pytorch() -> None:
    """Print install instructions when a CPU-only torch build is detected."""
    if torch.cuda.is_available():
        return
    version = torch.__version__.lower()
    if "+cpu" in version or torch.version.cuda is None:
        print(
            "\n*** CUDA unavailable: CPU-only PyTorch is installed. ***\n"
            "Install CUDA builds for your RTX 2070 Super (Python 3.11, CUDA 12.4 wheel):\n"
            "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124\n"
            "Then verify:\n"
            '  python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"\n'
        )


def should_use_wandb(logging_config: Dict[str, Any], debug: bool) -> bool:
    """Enable W&B only when explicitly configured and non-interactive."""
    if debug:
        return False
    if os.getenv("WANDB_MODE", "").lower() in {"disabled", "offline"}:
        return False
    if not logging_config.get("use_wandb", False):
        return False
    if not os.getenv("WANDB_API_KEY"):
        print(
            "W&B disabled: set logging.use_wandb: true in config and export WANDB_API_KEY, "
            "or run with WANDB_MODE=offline."
        )
        return False
    return True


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

    warn_if_cpu_only_pytorch()
    
    # Load configuration
    config = load_config(args.config)
    data_config = config.get("data", {})
    train_labels = resolve_from_root(
        data_config.get("train_labels", "data/processed/train_labels.csv")
    )
    active_tasks = resolve_active_tasks(config, train_labels)
    print(f"Active training tasks: {active_tasks}")

    # Initialize W&B (optional)
    logging_config = config.get("logging", {})
    use_wandb = should_use_wandb(logging_config, args.debug)
    wandb_logger = None
    if use_wandb:
        wandb_logger = WandbLogger(
            project=logging_config.get("project", "optiguard-ai"),
            name=f"train_{Path(args.config).stem}",
            config=config,
        )
    
    # Create model
    model = OphthalmoGuardLightning(config)
    
    # Create dataloaders
    data_config = config.get("data", {})
    training_config = config.get("training", {})
    train_loader, val_loader = create_dataloaders(
        train_dir=data_config.get("train_path", "data/processed/train"),
        val_dir=data_config.get("val_path", "data/processed/val"),
        train_labels=data_config.get("train_labels", "data/processed/train_labels.csv"),
        val_labels=data_config.get("val_labels", "data/processed/val_labels.csv"),
        batch_size=data_config.get("batch_size", 4),
        num_workers=data_config.get("num_workers", 0),
        image_size=data_config.get("crop_size", 224),
        preprocess_image_size=data_config.get("image_size", 256),
        crop_size=data_config.get("crop_size", 224),
        pin_memory=data_config.get("pin_memory", True),
        use_weighted_sampler=True,
        augmentation_config=config.get("augmentation", {}),
        active_tasks=active_tasks,
    )

    hardware_config = config.get("hardware", {})
    precision = resolve_trainer_precision(training_config)
    accelerator, devices = resolve_trainer_hardware(hardware_config)
    log_training_device(hardware_config, data_config, precision)

    checkpoint_config = config.get("checkpoint", {})
    callbacks = [
        ModelCheckpoint(
            dirpath=logging_config.get("save_dir", "models/checkpoints"),
            filename=checkpoint_config.get("filename", "epoch{epoch:02d}-auc{val/auc_dr:.3f}"),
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
    ]
    if wandb_logger is not None:
        callbacks.append(LearningRateMonitor(logging_interval="epoch"))
    if not args.debug:
        callbacks.append(RichProgressBar())

    trainer = pl.Trainer(
        max_epochs=training_config.get("max_epochs", 50),
        accelerator=accelerator,
        devices=devices,
        strategy=hardware_config.get("strategy", "auto"),
        precision=precision,
        accumulate_grad_batches=training_config.get("accumulate_grad_batches", 1),
        gradient_clip_val=training_config.get("gradient_clip_val", 1.0),
        callbacks=callbacks,
        logger=wandb_logger if wandb_logger is not None else False,
        log_every_n_steps=logging_config.get("log_every_n_steps", 50),
        fast_dev_run=args.debug,
        deterministic=True,
        enable_progress_bar=not args.debug,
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
    
    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
