"""Opus BCI Utilities Package"""

# Lazy imports to avoid dependency issues
def __getattr__(name):
    if name == 'EEGDataLoader':
        from .data_loader import EEGDataLoader
        return EEGDataLoader
    elif name == 'EEGDataset':
        from .data_loader import EEGDataset
        return EEGDataset
    elif name == 'EEGPreprocessor':
        from .preprocessing import EEGPreprocessor
        return EEGPreprocessor
    elif name == 'EEGAugmentor':
        from .augmentation import EEGAugmentor
        return EEGAugmentor
    elif name == 'CSPExtractor':
        from .features import CSPExtractor
        return CSPExtractor
    elif name == 'FrequencyFeatureExtractor':
        from .features import FrequencyFeatureExtractor
        return FrequencyFeatureExtractor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
