
import numpy as np


class AugmentationPipeline:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, x):
        # Supports (C, T) or (1, C, T) without mutating caller's array
        x = np.array(x, copy=True)
        n_channels = x.shape[-2]
        n_timepoints = x.shape[-1]

        # 1. Random Gaussian Noise
        if np.random.random() < self.p:
            noise = np.random.normal(0, 0.05, x.shape).astype(x.dtype, copy=False)
            x = x + noise

        # 2. Channel Dropout (Visual Cortex Blindness Simulation)
        if np.random.random() < self.p and n_channels > 0:
            max_drop = min(5, n_channels)
            num_drop = np.random.randint(1, max_drop + 1)
            channels = np.random.choice(n_channels, num_drop, replace=False)
            x[..., channels, :] = 0

        # 3. Time Shift (Jitter)
        if np.random.random() < self.p and n_timepoints > 1:
            max_shift = min(20, n_timepoints - 1)
            shift = np.random.randint(-max_shift, max_shift + 1)
            pad_width = [(0, 0)] * (x.ndim - 1)
            if shift > 0:
                x = np.pad(x[..., :-shift], pad_width + [(shift, 0)], mode='constant')
            elif shift < 0:
                shift = abs(shift)
                x = np.pad(x[..., shift:], pad_width + [(0, shift)], mode='constant')

        return x

def get_transforms(mode='train'):
    if mode == 'train':
        return AugmentationPipeline(p=0.4)
    else:
        return None
