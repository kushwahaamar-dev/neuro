
import numpy as np
import torch

class AugmentationPipeline:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, x):
        # x is numpy array (64, 656)
        
        # 1. Random Gaussian Noise
        if np.random.random() < self.p:
            noise = np.random.normal(0, 0.05, x.shape) # mean 0, std 0.05
            x = x + noise
            
        # 2. Channel Dropout (Visual Cortex Blindness Simulation)
        # Randomly zero out 1-5 channels
        if np.random.random() < self.p:
            num_drop = np.random.randint(1, 6)
            channels = np.random.choice(x.shape[0], num_drop, replace=False)
            x[channels, :] = 0
            
        # 3. Time Shift (Jitter)
        if np.random.random() < self.p:
            shift = np.random.randint(-20, 20)
            if shift > 0:
                # Shift right, pad left with zero
                x = np.pad(x[:, :-shift], ((0, 0), (shift, 0)), mode='constant')
            elif shift < 0:
                # Shift left, pad right with zero
                shift = abs(shift)
                x = np.pad(x[:, shift:], ((0, 0), (0, shift)), mode='constant')
                
        return x

def get_transforms(mode='train'):
    if mode == 'train':
        return AugmentationPipeline(p=0.4)
    else:
        return None
