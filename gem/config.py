
import os

class Config:
    # Paths
    BASE_PATH = "/Users/amar/Codes/NeuroTrack"
    DATA_PATH = os.path.join(BASE_PATH, "[Public] Dataset + Challenge Statement/Dataset")
    TRAIN_PATH = os.path.join(DATA_PATH, "Training")
    EVAL_PATH = os.path.join(DATA_PATH, "Evaluation")
    OUTPUT_PATH = os.path.join(BASE_PATH, "gem/outputs")
    
    # Data params
    NUM_CLASSES = 4
    CHANNELS = 64
    TIME_POINTS = 656  # As seen in inspect_data.py
    SAMPLING_RATE = 160 # Assuming 160Hz based on common PhysioNet datasets, or inferred later. 
                        # If not specified, we treat signal as raw sequence.
    
    # Training Loop
    BATCH_SIZE = 32
    EPOCHS = 100
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    LABEL_SMOOTHING = 0.1
    
    # K-Fold / Validation
    # We will use last 10 subjects of training set for validation to mimic a "hold-out" set
    VALIDATION_SUBJECTS = 10 
    
    # Model
    MODELS_TO_TRAIN = ["eegnet", "conformer", "atcnet", "shallow"] # Full Arsenal
    
    # Reproducibility
    SEED = 42

    @staticmethod
    def makedirs():
        os.makedirs(Config.OUTPUT_PATH, exist_ok=True)
