"""
Training & Evaluation Pipeline
===============================
Provides train/eval loops, metrics computation, early stopping,
and model checkpoint management.
"""

import os
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    classification_report, recall_score
)
from tqdm import tqdm

from config import (
    LEARNING_RATE, WEIGHT_DECAY, NUM_EPOCHS, PATIENCE,
    WARMUP_RATIO, DEVICE, SEED, CHECKPOINT_DIR, RESULTS_DIR,
    IDX_TO_EMOTION, NUM_CLASSES
)


# ============================================================
# Reproducibility
# ============================================================
def set_seed(seed: int = SEED):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# Learning Rate Scheduler with Warmup
# ============================================================
def get_linear_warmup_scheduler(
    optimizer: optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
):
    """Linear warmup then linear decay scheduler."""
    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(
            0.0,
            float(num_training_steps - current_step) /
            float(max(1, num_training_steps - num_warmup_steps))
        )
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ============================================================
# Early Stopping
# ============================================================
class EarlyStopping:
    """Early stopping to terminate training when validation loss stops improving."""

    def __init__(self, patience: int = PATIENCE, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        return self.should_stop


# ============================================================
# Training Loop
# ============================================================
def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scheduler=None,
    device=DEVICE,
) -> Dict[str, float]:
    """
    Train for one epoch.

    Returns:
        Dict with 'loss', 'accuracy'
    """
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    pbar = tqdm(train_loader, desc="Training", leave=False)
    for batch in pbar:
        waveforms = batch['waveform'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        logits = model(waveforms)
        loss = criterion(logits, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item() * len(labels)
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / len(all_labels)
    accuracy = accuracy_score(all_labels, all_preds)

    return {'loss': avg_loss, 'accuracy': accuracy}


# ============================================================
# Evaluation Loop
# ============================================================
@torch.no_grad()
def evaluate(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    device=DEVICE,
) -> Dict:
    """
    Evaluate the model on a test/validation set.

    Returns:
        Dict with 'loss', 'accuracy', 'wa' (weighted accuracy),
        'ua' (unweighted accuracy), 'f1_weighted', 'f1_macro',
        'predictions', 'labels', 'confusion_matrix'
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    pbar = tqdm(test_loader, desc="Evaluating", leave=False)
    for batch in pbar:
        waveforms = batch['waveform'].to(device)
        labels = batch['label'].to(device)

        logits = model(waveforms)
        loss = criterion(logits, labels)

        total_loss += loss.item() * len(labels)
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(all_labels)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Metrics
    wa = accuracy_score(all_labels, all_preds)  # Weighted Accuracy
    ua = recall_score(all_labels, all_preds, average='macro')  # Unweighted Accuracy
    f1_w = f1_score(all_labels, all_preds, average='weighted')
    f1_m = f1_score(all_labels, all_preds, average='macro')
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(NUM_CLASSES)))

    # Per-class report
    target_names = [IDX_TO_EMOTION[i] for i in range(NUM_CLASSES)]
    report = classification_report(
        all_labels, all_preds,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        'loss': avg_loss,
        'accuracy': wa,
        'wa': wa,
        'ua': ua,
        'f1_weighted': f1_w,
        'f1_macro': f1_m,
        'predictions': all_preds,
        'labels': all_labels,
        'confusion_matrix': cm,
        'classification_report': report,
    }


# ============================================================
# Full Training Pipeline
# ============================================================
def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    model_name: str = "model",
    num_epochs: int = NUM_EPOCHS,
    learning_rate: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = PATIENCE,
    device=DEVICE,
) -> Tuple[nn.Module, Dict]:
    """
    Full training pipeline with:
    - AdamW optimizer
    - Linear warmup + decay schedule
    - Early stopping
    - Best model checkpointing

    Args:
        model: The model to train
        train_loader: Training DataLoader
        val_loader: Validation/Test DataLoader
        model_name: Name for saving checkpoints
        ... (other hyperparameters)

    Returns:
        (best_model, training_history)
    """
    set_seed()

    # Loss function (with class weights if imbalanced)
    criterion = nn.CrossEntropyLoss()

    # Optimizer: only optimize trainable parameters
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    # Scheduler
    num_training_steps = len(train_loader) * num_epochs
    num_warmup_steps = int(num_training_steps * WARMUP_RATIO)
    scheduler = get_linear_warmup_scheduler(optimizer, num_warmup_steps, num_training_steps)

    # Early stopping
    early_stopping = EarlyStopping(patience=patience)

    # Training history
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'val_wa': [], 'val_ua': [], 'val_f1': [],
    }

    best_val_f1 = 0.0
    best_epoch = 0
    checkpoint_path = CHECKPOINT_DIR / f"{model_name}_best.pt"

    print(f"\n{'='*60}")
    print(f"Training: {model_name}")
    print(f"  Epochs: {num_epochs} | LR: {learning_rate} | Device: {device}")
    print(f"  Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")
    print(f"{'='*60}\n")

    for epoch in range(1, num_epochs + 1):
        start_time = time.time()

        # Train
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, device)

        # Evaluate
        val_metrics = evaluate(model, val_loader, criterion, device)

        elapsed = time.time() - start_time

        # Log
        print(f"Epoch {epoch:>3}/{num_epochs} ({elapsed:.1f}s) | "
              f"Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['accuracy']:.4f} | "
              f"Val Loss: {val_metrics['loss']:.4f} WA: {val_metrics['wa']:.4f} "
              f"UA: {val_metrics['ua']:.4f} F1: {val_metrics['f1_macro']:.4f}")

        # History
        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_wa'].append(val_metrics['wa'])
        history['val_ua'].append(val_metrics['ua'])
        history['val_f1'].append(val_metrics['f1_macro'])

        # Save best model
        if val_metrics['f1_macro'] > best_val_f1:
            best_val_f1 = val_metrics['f1_macro']
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_metrics': {k: v for k, v in val_metrics.items()
                               if k not in ('predictions', 'labels', 'confusion_matrix', 'classification_report')},
            }, checkpoint_path)
            print(f"  → Saved best model (F1={best_val_f1:.4f})")

        # Early stopping check
        if early_stopping(val_metrics['loss']):
            print(f"\n⏹ Early stopping triggered at epoch {epoch}")
            break

    # Load best model
    print(f"\n✅ Training complete. Best epoch: {best_epoch} (F1={best_val_f1:.4f})")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])

    return model, history


# ============================================================
# Save Results
# ============================================================
def save_results(results: Dict, filename: str, output_dir: Path = RESULTS_DIR):
    """Save evaluation results to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / filename

    # Convert numpy types to Python types for JSON serialization
    serializable = {}
    for k, v in results.items():
        if isinstance(v, np.ndarray):
            serializable[k] = v.tolist()
        elif isinstance(v, (np.integer, np.floating)):
            serializable[k] = float(v)
        else:
            serializable[k] = v

    with open(filepath, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"[INFO] Results saved to {filepath}")


# ============================================================
# Quick Test
# ============================================================
if __name__ == "__main__":
    print("Training pipeline module loaded successfully ✅")
    print(f"Device: {DEVICE}")
    print(f"Checkpoint dir: {CHECKPOINT_DIR}")
    print(f"Results dir: {RESULTS_DIR}")
