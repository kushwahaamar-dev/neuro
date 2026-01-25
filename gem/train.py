
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
import numpy as np
from config import Config
from dataset import NeuroTrackDataset, get_train_val_files
from models import EEGNet, EEGConformer, ATCNet, ShallowConvNet
from utils import seed_everything, get_logger, count_parameters

def mixup_data(x, y, alpha=0.2):
    '''Returns mixed inputs, pairs of targets, and lambda'''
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
    all_preds = []
    all_labels = []
    
    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        
        if use_mixup:
            inputs, targets_a, targets_b, lam = mixup_data(inputs, targets, alpha=0.5) # Tune alpha? 0.5 is usually good
            outputs = model(inputs)
            loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
        else:
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        optimizer.step()
        if scheduler:
            scheduler.step()
            
        running_loss += loss.item() * inputs.size(0)
        
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        # For accuracy with mixup, just use argmax of output vs original targets isn't quite right but we can approx
        # Or just log loss. Let's log labels for consistency but know accuracy is noisy under mixup
        if use_mixup:
             # Just use targets_a for quick logging, or skip
             all_labels.extend(targets_a.cpu().numpy())
        else:
             all_labels.extend(targets.cpu().numpy())
        
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    
    return epoch_loss, epoch_acc

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            running_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(targets.cpu().numpy())
            
    val_loss = running_loss / len(loader.dataset)
    val_acc = accuracy_score(all_labels, all_preds)
    
    return val_loss, val_acc

def main():
    Config.makedirs()
    logger = get_logger("train", os.path.join(Config.OUTPUT_PATH, "train.log"))
    seed_everything(Config.SEED)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Data
    logger.info("Preparing data...")
    train_files, val_files = get_train_val_files(Config.TRAIN_PATH, Config.VALIDATION_SUBJECTS)
    
    train_dataset = NeuroTrackDataset(train_files, mode='train')
    val_dataset = NeuroTrackDataset(val_files, mode='train') # validation is also 'train' mode to return labels
    
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
    
    logger.info(f"Train subjects: {len(train_files)}, Val subjects: {len(val_files)}")
    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    for model_name in Config.MODELS_TO_TRAIN:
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
        logger.info(f"Parameters: {count_parameters(model)}")
        
        criterion = nn.CrossEntropyLoss(label_smoothing=Config.LABEL_SMOOTHING)
        optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
        
        # Gem-X Upgrade: OneCycleLR
        # Steps = epochs * len(loader)
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, 
            max_lr=Config.LEARNING_RATE, 
            steps_per_epoch=len(train_loader), 
            epochs=Config.EPOCHS,
            pct_start=0.3, # 30% warmup
            div_factor=25.0,
            final_div_factor=1000.0
        )
        
        best_acc = 0.0
        
        for epoch in range(Config.EPOCHS):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scheduler)
            val_loss, val_acc = validate(model, val_loader, criterion, device)
            
            logger.info(f"Epoch {epoch+1}/{Config.EPOCHS} - T.Loss: {train_loss:.4f} T.Acc: {train_acc:.4f} - V.Loss: {val_loss:.4f} V.Acc: {val_acc:.4f}")
            
            if val_acc > best_acc:
                best_acc = val_acc
                save_path = os.path.join(Config.OUTPUT_PATH, f"{model_name}_best.pth")
                torch.save(model.state_dict(), save_path)
                logger.info(f"New best model saved! ({val_acc:.4f})")
                
        logger.info(f"Best Validation Accuracy for {model_name}: {best_acc:.4f}")

if __name__ == "__main__":
    main()
