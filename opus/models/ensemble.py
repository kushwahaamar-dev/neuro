"""
Ensemble Classifier for EEG Motor Imagery Classification

Combines multiple models and feature extraction methods:
- Deep learning models (EEGNet, CTNet, DeepConvNet)
- Traditional ML with CSP features (SVM, Random Forest, XGBoost)

Uses various ensemble strategies:
- Soft voting (probability averaging)
- Hard voting (majority voting)
- Stacking (meta-learner)
- Weighted averaging
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Union
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Optional imports
try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    xgb = None
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:
    lgb = None
    HAS_LGB = False


class DeepModelWrapper:
    """
    Wrapper for PyTorch models to provide sklearn-like interface.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get probability predictions."""
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            logits = self.model(X_tensor)
            probs = F.softmax(logits, dim=1)
            return probs.cpu().numpy()
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Get class predictions."""
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)


class CSPClassifier(BaseEstimator, ClassifierMixin):
    """
    CSP + Traditional ML Classifier.
    
    Extracts CSP features and trains a traditional ML classifier.
    """
    
    def __init__(
        self,
        n_components: int = 6,
        classifier: str = 'svm',
        **classifier_kwargs
    ):
        """
        Args:
            n_components: Number of CSP components
            classifier: Type of classifier ('svm', 'rf', 'xgb', 'lgb')
            **classifier_kwargs: Additional arguments for the classifier
        """
        from ..utils.features import CSPExtractor
        
        self.n_components = n_components
        self.classifier_type = classifier
        self.classifier_kwargs = classifier_kwargs
        
        self.csp = CSPExtractor(n_components=n_components)
        self.scaler = StandardScaler()
        
        # Initialize classifier
        if classifier == 'svm':
            self.clf = SVC(
                kernel='rbf',
                probability=True,
                C=classifier_kwargs.get('C', 1.0),
                gamma=classifier_kwargs.get('gamma', 'scale')
            )
        elif classifier == 'rf':
            self.clf = RandomForestClassifier(
                n_estimators=classifier_kwargs.get('n_estimators', 200),
                max_depth=classifier_kwargs.get('max_depth', 10),
                random_state=42
            )
        elif classifier == 'xgb':
            if not HAS_XGB:
                raise ImportError("xgboost not installed. Install with: pip install xgboost")
            self.clf = xgb.XGBClassifier(
                n_estimators=classifier_kwargs.get('n_estimators', 200),
                max_depth=classifier_kwargs.get('max_depth', 6),
                learning_rate=classifier_kwargs.get('learning_rate', 0.1),
                random_state=42,
                use_label_encoder=False,
                eval_metric='mlogloss'
            )
        elif classifier == 'lgb':
            if not HAS_LGB:
                raise ImportError("lightgbm not installed. Install with: pip install lightgbm")
            self.clf = lgb.LGBMClassifier(
                n_estimators=classifier_kwargs.get('n_estimators', 200),
                max_depth=classifier_kwargs.get('max_depth', 6),
                learning_rate=classifier_kwargs.get('learning_rate', 0.1),
                random_state=42,
                verbose=-1
            )
        else:
            raise ValueError(f"Unknown classifier: {classifier}")
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit the CSP extractor and classifier."""
        # Extract CSP features
        X_csp = self.csp.fit_transform(X, y)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X_csp)
        
        # Fit classifier
        self.clf.fit(X_scaled, y)
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get probability predictions."""
        X_csp = self.csp.transform(X)
        X_scaled = self.scaler.transform(X_csp)
        return self.clf.predict_proba(X_scaled)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Get class predictions."""
        return np.argmax(self.predict_proba(X), axis=1)


class FrequencyFeatureClassifier(BaseEstimator, ClassifierMixin):
    """
    Classifier using frequency-domain features.
    """
    
    def __init__(self, classifier: str = 'rf', **classifier_kwargs):
        from ..utils.features import FrequencyFeatureExtractor, HjorthParameterExtractor
        
        self.freq_extractor = FrequencyFeatureExtractor()
        self.hjorth_extractor = HjorthParameterExtractor()
        self.scaler = StandardScaler()
        self.classifier_type = classifier
        
        if classifier == 'rf':
            self.clf = RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                random_state=42
            )
        elif classifier == 'xgb' and HAS_XGB:
            self.clf = xgb.XGBClassifier(
                n_estimators=200,
                max_depth=6,
                random_state=42,
                use_label_encoder=False,
                eval_metric='mlogloss'
            )
        else:
            self.clf = GradientBoostingClassifier(
                n_estimators=200,
                max_depth=6,
                random_state=42
            )
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        freq_features = self.freq_extractor.fit_transform(X)
        hjorth_features = self.hjorth_extractor.fit_transform(X)
        features = np.hstack([freq_features, hjorth_features])
        
        features_scaled = self.scaler.fit_transform(features)
        self.clf.fit(features_scaled, y)
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        freq_features = self.freq_extractor.transform(X)
        hjorth_features = self.hjorth_extractor.transform(X)
        features = np.hstack([freq_features, hjorth_features])
        
        features_scaled = self.scaler.transform(features)
        return self.clf.predict_proba(features_scaled)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


class EnsembleClassifier:
    """
    Ensemble classifier combining multiple models.
    
    Supports various voting strategies:
    - 'soft': Average predicted probabilities
    - 'hard': Majority voting on predicted classes
    - 'weighted': Weighted average of probabilities
    - 'stacking': Train meta-learner on base model predictions
    """
    
    def __init__(
        self,
        models: List[Tuple[str, Union[nn.Module, BaseEstimator]]],
        voting: str = 'soft',
        weights: Optional[List[float]] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Args:
            models: List of (name, model) tuples
            voting: Voting strategy ('soft', 'hard', 'weighted', 'stacking')
            weights: Model weights for weighted voting
            device: Device for PyTorch models
        """
        self.models = []
        self.model_names = []
        self.voting = voting
        self.device = device
        
        for name, model in models:
            self.model_names.append(name)
            if isinstance(model, nn.Module):
                self.models.append(DeepModelWrapper(model, device))
            else:
                self.models.append(model)
        
        raw_weights = np.array(
            weights if weights is not None else [1.0] * len(self.models),
            dtype=np.float64,
        )
        if len(raw_weights) != len(self.models):
            raise ValueError(
                f"Expected {len(self.models)} weights, got {len(raw_weights)}"
            )
        if len(raw_weights) > 0:
            if np.any(raw_weights < 0) or np.sum(raw_weights) <= 0:
                raise ValueError("Ensemble weights must be non-negative with positive sum")
            self.weights = raw_weights / np.sum(raw_weights)
        else:
            self.weights = raw_weights
        
        self.meta_learner = None
        if voting == 'stacking':
            self.meta_learner = LogisticRegression(max_iter=1000)
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Fit ensemble (only needed for stacking).
        
        For stacking, fits the meta-learner on base model predictions.
        """
        if self.voting == 'stacking':
            # Get predictions from all models
            all_probs = []
            for model in self.models:
                probs = model.predict_proba(X)
                all_probs.append(probs)
            
            # Stack predictions as features
            meta_features = np.hstack(all_probs)
            
            # Fit meta-learner
            self.meta_learner.fit(meta_features, y)
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get ensemble probability predictions."""
        all_probs = []
        valid_indices = []

        for idx, model in enumerate(self.models):
            try:
                probs = model.predict_proba(X)
                all_probs.append(probs)
                valid_indices.append(idx)
            except Exception as e:
                print(f"Warning: Model prediction failed: {e}")
                continue

        if not all_probs:
            raise ValueError("All models failed to predict")

        all_probs = np.array(all_probs)  # (n_valid_models, n_samples, n_classes)

        if self.voting == 'soft':
            return np.mean(all_probs, axis=0)

        elif self.voting == 'weighted':
            active_weights = self.weights[valid_indices]
            weight_sum = np.sum(active_weights)
            if weight_sum <= 0:
                active_weights = np.full(len(valid_indices), 1.0 / len(valid_indices))
            else:
                active_weights = active_weights / weight_sum
            return np.tensordot(active_weights, all_probs, axes=([0], [0]))

        elif self.voting == 'stacking':
            meta_features = all_probs.transpose(1, 0, 2).reshape(X.shape[0], -1)
            return self.meta_learner.predict_proba(meta_features)

        else:
            raise ValueError(f"Unknown voting method: {self.voting}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Get ensemble class predictions."""
        if self.voting == 'hard':
            # Majority voting
            all_preds = []
            for model in self.models:
                preds = model.predict(X)
                all_preds.append(preds)
            
            all_preds = np.array(all_preds)  # (n_models, n_samples)
            
            # Vote for each sample
            from scipy import stats
            final_preds = stats.mode(all_preds, axis=0, keepdims=False)[0]
            return final_preds
        else:
            probs = self.predict_proba(X)
            return np.argmax(probs, axis=1)
    
    def get_model_scores(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Dict[str, float]:
        """Get individual model accuracies."""
        from sklearn.metrics import accuracy_score
        
        scores = {}
        for name, model in zip(self.model_names, self.models):
            preds = model.predict(X)
            scores[name] = accuracy_score(y, preds)
        
        return scores


class OptimizedWeightEnsemble(EnsembleClassifier):
    """
    Ensemble with optimized weights learned from validation data.
    """
    
    def __init__(
        self,
        models: List[Tuple[str, Union[nn.Module, BaseEstimator]]],
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        super().__init__(models, voting='weighted', device=device)
    
    def optimize_weights(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        n_trials: int = 100
    ):
        """
        Optimize ensemble weights using validation data.
        
        Uses random search to find optimal weights.
        """
        from sklearn.metrics import accuracy_score
        
        # Get all model predictions
        all_probs = []
        for model in self.models:
            probs = model.predict_proba(X_val)
            all_probs.append(probs)
        all_probs = np.array(all_probs)
        
        best_acc = 0
        best_weights = self.weights.copy()
        
        for _ in range(n_trials):
            # Random weights
            weights = np.random.dirichlet(np.ones(len(self.models)))
            
            # Weighted average
            ensemble_probs = np.tensordot(weights, all_probs, axes=([0], [0]))
            preds = np.argmax(ensemble_probs, axis=1)
            
            acc = accuracy_score(y_val, preds)
            if acc > best_acc:
                best_acc = acc
                best_weights = weights
        
        self.weights = best_weights
        print(f"Optimized weights: {dict(zip(self.model_names, self.weights))}")
        print(f"Validation accuracy: {best_acc:.4f}")
        
        return self


def create_full_ensemble(
    n_channels: int = 64,
    n_timepoints: int = 656,
    n_classes: int = 4,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
) -> EnsembleClassifier:
    """
    Create a comprehensive ensemble with all model types.
    
    Returns:
        EnsembleClassifier with multiple models
    """
    from .eegnet import EEGNet, EEGNetAttention
    from .ctnet import CTNet, TCFormer
    from .deepconv import ShallowConvNet, DeepConvNet, EEGResNet
    
    models = [
        ('eegnet', EEGNet(n_channels, n_timepoints, n_classes)),
        ('eegnet_attn', EEGNetAttention(n_channels, n_timepoints, n_classes)),
        ('ctnet', CTNet(n_channels, n_timepoints, n_classes)),
        ('tcformer', TCFormer(n_channels, n_timepoints, n_classes)),
        ('shallowconv', ShallowConvNet(n_channels, n_timepoints, n_classes)),
        ('deepconv', DeepConvNet(n_channels, n_timepoints, n_classes)),
        ('resnet', EEGResNet(n_channels, n_timepoints, n_classes)),
    ]
    
    # Note: CSP classifiers need to be fitted separately since they require
    # sklearn-style fit() with labels
    
    return OptimizedWeightEnsemble(models, device=device)


if __name__ == '__main__':
    # Test ensemble
    print("Testing Ensemble Classifier...")
    
    from .eegnet import EEGNet
    from .ctnet import CTNet
    
    n_channels = 64
    n_timepoints = 656
    n_classes = 4
    
    # Create models
    model1 = EEGNet(n_channels, n_timepoints, n_classes)
    model2 = CTNet(n_channels, n_timepoints, n_classes)
    
    # Create ensemble
    ensemble = EnsembleClassifier([
        ('eegnet', model1),
        ('ctnet', model2)
    ], voting='soft')
    
    # Test prediction
    X = np.random.randn(16, n_channels, n_timepoints).astype(np.float32)
    
    probs = ensemble.predict_proba(X)
    preds = ensemble.predict(X)
    
    print(f"Ensemble probs shape: {probs.shape}")
    print(f"Ensemble preds shape: {preds.shape}")
