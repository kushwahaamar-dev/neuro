
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
import numpy as np
import pickle
from config import Config
from dataset import NeuroTrackDataset, get_train_val_files
from models import EEGNet, EEGConformer, ATCNet, ShallowConvNet
from models_rocket import RocketWrapper
from utils import seed_everything, get_logger, count_parameters

# Mixup utils locally
def mixup_data(x, y, alpha=0.2):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

def train_one_epoch(model, loader, criterion, optimizer, device, scheduler=None, use_mixup=True):
    model.train()
    running_loss = 0.0
    
    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(device), targets.to(device)
        
        # Robust Dimension Check: Ensure (B, 1, C, T)
        if inputs.ndim == 3:
            inputs = inputs.unsqueeze(1)
            
        optimizer.zero_grad()
        
        if use_mixup:
            inputs, targets_a, targets_b, lam = mixup_data(inputs, targets, alpha=0.4) 
            outputs = model(inputs)
            loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
        else:
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler:
            scheduler.step()
            
        running_loss += loss.item() * inputs.size(0)
        
    return running_loss / len(loader.dataset)

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if inputs.ndim == 3:
                inputs = inputs.unsqueeze(1)
                
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            running_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(targets.cpu().numpy())
            
    val_loss = running_loss / len(loader.dataset)
    val_acc = accuracy_score(all_labels, all_preds)
    return val_loss, val_acc

def optimize_weights(models_dict, val_loader, device, y_val_true):
    # Determine weights via random search
    print("Optimizing Ensemble Weights...")
    
    # Get probs for all models
    model_probs = {}
    for name, model in models_dict.items():
        probs_list = []
        if name == "ROCKET":
            # ROCKET needs numpy X
            X_val_np = val_loader.dataset.X # (N, C, T) - already in memory in dataset
            # But dataset transform might be tensor? 
            # dataset.X is numpy. 
            # We assume val_loader.dataset has same order as y_val_true
            p = model.predict_proba(X_val_np)
            probs_list = p
        else:
            model.eval()
            with torch.no_grad():
                for inputs, _ in val_loader:
                    inputs = inputs.to(device)
                    # Robust Dimension Check
                    if inputs.ndim == 3:
                        inputs = inputs.unsqueeze(1)
                        
                    out = model(inputs)
                    p = torch.softmax(out, dim=1).cpu().numpy()
                    probs_list.append(p)
            probs_list = np.concatenate(probs_list, axis=0)
            
        model_probs[name] = probs_list
        
    names = list(models_dict.keys())
    best_acc = 0
    best_weights = {n: 1.0/len(names) for n in names}
    
    for _ in range(1000):
        w = np.random.dirichlet(np.ones(len(names)))
        
        ensemble_p = np.zeros_like(model_probs[names[0]])
        for i, n in enumerate(names):
            ensemble_p += w[i] * model_probs[n]
            
        preds = np.argmax(ensemble_p, axis=1)
        acc = accuracy_score(y_val_true, preds)
        
        if acc > best_acc:
            best_acc = acc
            best_weights = {n: w[i] for i, n in enumerate(names)}
            
    print(f"Best Ensemble Acc: {best_acc:.4f}")
    print(f"Weights: {best_weights}")
    
    # Save weights
    with open(os.path.join(Config.OUTPUT_PATH, "ensemble_weights.pkl"), 'wb') as f:
        pickle.dump(best_weights, f)
        
    return best_weights

def main():
    Config.makedirs()
    logger = get_logger("train_x", os.path.join(Config.OUTPUT_PATH, "train_x.log"))
    seed_everything(Config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    train_files, val_files = get_train_val_files(Config.TRAIN_PATH, Config.VALIDATION_SUBJECTS)
    
    train_dataset = NeuroTrackDataset(train_files, mode='train')
    val_dataset = NeuroTrackDataset(val_files, mode='train')
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
    
    # Store trained models
    trained_models = {}
    
    # 1. Train ROCKET
    logger.info("--- Training ROCKET (MiniRocket-Like) ---")
    try:
        rocket = RocketWrapper()
        # ROCKET needs (N, C, T)
        # Train dataset X is stored in .X
        rocket.fit(train_dataset.X, train_dataset.y)
        
        # Val
        if val_dataset.X.ndim == 4: # Handle dimension mismatch if any
             val_dataset.X = val_dataset.X.squeeze(1)
             
        val_pred = rocket.predict(val_dataset.X)
        val_acc = accuracy_score(val_dataset.y, val_pred)
        logger.info(f"ROCKET Validation Acc: {val_acc:.4f}")
        
        rocket.save(os.path.join(Config.OUTPUT_PATH, "rocket.pkl"))
        trained_models["ROCKET"] = rocket
    except Exception as e:
        logger.error(f"ROCKET failed: {e}")

    # 2. Train Deep Models
    # optimization: Reduce models for <1hr training
    dl_models = ["eegnet", "shallow"] 
    # Config overrides
    Config.EPOCHS = 25
    
    for model_name in dl_models:
        logger.info(f"--- Training {model_name} ---")
        
        if model_name == "eegnet":
            model = EEGNet(nb_classes=Config.NUM_CLASSES, Chans=Config.CHANNELS, Samples=Config.TIME_POINTS)
        elif model_name == "conformer":
            model = EEGConformer(nb_classes=Config.NUM_CLASSES, Chans=Config.CHANNELS, Samples=Config.TIME_POINTS)
        elif model_name == "atcnet":
            model = ATCNet(nb_classes=Config.NUM_CLASSES, Chans=Config.CHANNELS, Samples=Config.TIME_POINTS)
        elif model_name == "shallow":
            model = ShallowConvNet(nb_classes=Config.NUM_CLASSES, Chans=Config.CHANNELS, Samples=Config.TIME_POINTS)
            
        model = model.to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=Config.LABEL_SMOOTHING)
        optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
        
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, 
            max_lr=Config.LEARNING_RATE, 
            steps_per_epoch=len(train_loader), 
            epochs=Config.EPOCHS,
            pct_start=0.3
        )
        
        best_acc = 0.0
        
        for epoch in range(Config.EPOCHS):
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, scheduler)
            val_loss, val_acc = validate(model, val_loader, criterion, device)
            
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.state_dict(), os.path.join(Config.OUTPUT_PATH, f"{model_name}_best.pth"))
            
            # Log every epoch for short run
            logger.info(f"Ep {epoch+1} - Loss: {train_loss:.3f} - Val Acc: {val_acc:.3f} (Best: {best_acc:.3f})")

        # Load best for ensemble
        model.load_state_dict(torch.load(os.path.join(Config.OUTPUT_PATH, f"{model_name}_best.pth")))
        trained_models[model_name] = model
        logger.info(f"{model_name} Finished. Best Acc: {best_acc:.4f}")

    # 3. Optimize Ensemble
    optimize_weights(trained_models, val_loader, device, val_dataset.y)
    logger.info("Training Complete.")

if __name__ == "__main__":
    main()
