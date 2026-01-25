"""
Opus BCI Models Package

Contains 11 state-of-the-art deep learning architectures for EEG classification:
- EEGNet, EEGNetAttention (compact, efficient)
- CTNet, TCFormer (hybrid CNN-Transformer)
- ShallowConvNet, DeepConvNet, EEGResNet (classic deep learning)
- ATCNet (attention + TCN)
- EEGConformer (canonical conformer)
- STGNN (graph neural network)
- MixNet (multi-scale)
"""

# Lazy imports to avoid dependency issues
def __getattr__(name):
    # EEGNet variants
    if name == 'EEGNet':
        from .eegnet import EEGNet
        return EEGNet
    elif name == 'EEGNetAttention':
        from .eegnet import EEGNetAttention
        return EEGNetAttention
    
    # CNN-Transformer hybrids
    elif name == 'CTNet':
        from .ctnet import CTNet
        return CTNet
    elif name == 'TCFormer':
        from .ctnet import TCFormer
        return TCFormer
    elif name == 'TransformerEncoder':
        from .ctnet import TransformerEncoder
        return TransformerEncoder
    
    # Classic deep learning
    elif name == 'DeepConvNet':
        from .deepconv import DeepConvNet
        return DeepConvNet
    elif name == 'ShallowConvNet':
        from .deepconv import ShallowConvNet
        return ShallowConvNet
    elif name == 'EEGResNet':
        from .deepconv import EEGResNet
        return EEGResNet
    
    # Advanced 2025 architectures
    elif name == 'ATCNet':
        from .advanced import ATCNet
        return ATCNet
    elif name == 'EEGConformer':
        from .advanced import EEGConformer
        return EEGConformer
    elif name == 'STGNN':
        from .advanced import STGNN
        return STGNN
    elif name == 'MixNet':
        from .advanced import MixNet
        return MixNet
    
    # Ensemble
    elif name == 'EnsembleClassifier':
        from .ensemble import EnsembleClassifier
        return EnsembleClassifier
    
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# List all available models
ALL_MODELS = [
    'EEGNet',
    'EEGNetAttention', 
    'CTNet',
    'TCFormer',
    'ShallowConvNet',
    'DeepConvNet',
    'EEGResNet',
    'ATCNet',
    'EEGConformer',
    'STGNN',
    'MixNet',
]
