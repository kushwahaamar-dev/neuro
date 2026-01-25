
import os
import glob
import numpy as np
import torch
import torch.nn.functional as F
import pickle
from config import Config
from dataset import NeuroTrackDataset
from models import EEGNet, EEGConformer, ATCNet, ShallowConvNet
from models_rocket import RocketWrapper
from utils import seed_everything

def get_mapping():
    return {
        0: 'left_hand',
        1: 'right_hand',
        2: 'both_hands',
        3: 'both_feet'
    }

def main():
    seed_everything(Config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load Weights
    weights_path = os.path.join(Config.OUTPUT_PATH, "ensemble_weights.pkl")
    weights = None
    if os.path.exists(weights_path):
        with open(weights_path, 'rb') as f:
            weights = pickle.load(f)
        print(f"Loaded Ensemble Weights: {weights}")
    else:
        print("No weights found. Using uniform weighting.")
        
    # Load Models
    models = {}
    
    # 1. ROCKET
    rocket_path = os.path.join(Config.OUTPUT_PATH, 'rocket.pkl')
    if os.path.exists(rocket_path):
        try:
            with open(rocket_path, 'rb') as f:
                models["ROCKET"] = pickle.load(f)
            print("Loaded ROCKET")
        except Exception as e:
            print(f"Failed to load ROCKET: {e}")

    # 2. Deep Models
    dl_configs = {
        "eegnet": EEGNet,
        "conformer": EEGConformer,
        "atcnet": ATCNet,
        "shallow": ShallowConvNet
    }

    for name, model_cls in dl_configs.items():
        if name in Config.MODELS_TO_TRAIN:
            path = os.path.join(Config.OUTPUT_PATH, f"{name}_best.pth")
            if os.path.exists(path):
                m = model_cls(nb_classes=Config.NUM_CLASSES, Chans=Config.CHANNELS, Samples=Config.TIME_POINTS)
                m.load_state_dict(torch.load(path, map_location=device))
                m.to(device)
                m.eval()
                models[name] = m
                print(f"Loaded {name}")

    if not models:
        print("No models found!")
        return

    # Process evaluation files
    search_path = os.path.join(glob.escape(Config.EVAL_PATH), "X_eval_*.npy")
    eval_files = glob.glob(search_path)
    
    if not eval_files:
         print(f"No X_eval_*.npy files found in {Config.EVAL_PATH}. Trying fallback...")
         search_path = os.path.join(glob.escape(Config.EVAL_PATH), "*.npy")
         eval_files = glob.glob(search_path)
         
    print(f"Found {len(eval_files)} evaluation files.")
    
    id_to_label = get_mapping()
    
    for fpath in eval_files:
        fname = os.path.basename(fpath)
        if fname.startswith("X_test_"):
             participant_id = fname.replace("X_test_", "").replace(".npy", "")
        elif fname.startswith("X_eval_"):
             participant_id = fname.replace("X_eval_", "").replace(".npy", "")
        else:
             participant_id = fname.replace(".npy", "")
             
        # Load data
        # IMPORTANT: NeuroTrackDataset handles normalization. 
        # Check if we need to set mode='test' to ensure same normalization?
        # Yes, dataset.py now does Per-Sample normalization, so it is consistent.
        ds = NeuroTrackDataset([fpath], mode='test')
        loader = torch.utils.data.DataLoader(ds, batch_size=Config.BATCH_SIZE, shuffle=False)
        
        all_probs = []
        
        # We need to collect probabilities for the whole file
        # ROCKET needs full array if possible or batch
        
        # Strategy:
        # 1. Get ROCKET probs for entire X (efficient)
        # 2. Get DL probs per batch
        
        X_full = ds.X # Numpy (N, C, T)
        N = X_full.shape[0]
        
        # Initialize final probs
        final_probs = np.zeros((N, Config.NUM_CLASSES))
        
        # Predict ROCKET
        
        # Predict Deep Models
        dl_probs_list = []
        with torch.no_grad():
             for inputs in loader:
                inputs = inputs.to(device)
                
                # Robust Dimension Check
                if inputs.ndim == 3:
                     inputs = inputs.unsqueeze(1)
                     
                batch_p = np.zeros((inputs.size(0), Config.NUM_CLASSES))
                count = 0
                
                for name, model in models.items():
                    if name == "ROCKET": continue
                    
                    w = weights.get(name, 1.0) if weights else 1.0
                    out = model(inputs)
                    p = F.softmax(out, dim=1).cpu().numpy()
                    batch_p += w * p
                    
                dl_probs_list.append(batch_p)
                
        dl_probs = np.concatenate(dl_probs_list, axis=0)
        final_probs = dl_probs
        
        # Add ROCKET contribution (Only once)
        if "ROCKET" in models:
             w = weights.get("ROCKET", 1.0) if weights else 1.0
             print(f"Predicting ROCKET (w={w:.2f})...")
             p = models["ROCKET"].predict_proba(X_full)
             final_probs += w * p

        predictions = np.argmax(final_probs, axis=1)
        
        str_preds = [id_to_label[p] for p in predictions]
        
        dt = np.dtype([('limb', 'O')])
        submission_array = np.array([(s,) for s in str_preds], dtype=dt)
        
        out_name = f"y_pred_{participant_id}.npy"
        out_path = os.path.join(Config.OUTPUT_PATH, out_name)
        
        np.save(out_path, submission_array)
        print(f"Saved {out_path}")

if __name__ == "__main__":
    main()
