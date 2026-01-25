"""
Feature Extraction Module for EEG Motor Imagery Classification

Implements classical and advanced feature extraction methods:
- Common Spatial Patterns (CSP)
- Power Spectral Density (PSD) features
- Time-domain features
- Wavelet features
- Hjorth parameters
"""

import numpy as np
from scipy import signal
from scipy.linalg import eigh
import pywt
from typing import Dict, List, Tuple, Optional
from sklearn.base import BaseEstimator, TransformerMixin


class CSPExtractor(BaseEstimator, TransformerMixin):
    """
    Common Spatial Pattern (CSP) Feature Extractor.
    
    CSP is the gold standard for motor imagery classification,
    finding spatial filters that maximize variance ratio between classes.
    
    For multi-class problems, uses One-vs-Rest (OvR) approach.
    """
    
    def __init__(
        self,
        n_components: int = 6,
        reg: float = 0.01,
        log: bool = True
    ):
        """
        Args:
            n_components: Number of CSP components (filters) per class pair
            reg: Regularization parameter for covariance matrix
            log: Apply log transform to features (recommended)
        """
        self.n_components = n_components
        self.reg = reg
        self.log = log
        self.filters_ = {}  # Spatial filters for each class pair
        self.classes_ = None
    
    def _compute_covariance(self, X: np.ndarray) -> np.ndarray:
        """
        Compute normalized covariance matrix.
        
        Args:
            X: EEG data, shape (n_epochs, n_channels, n_timepoints)
            
        Returns:
            Mean covariance matrix, shape (n_channels, n_channels)
        """
        n_epochs, n_channels, n_timepoints = X.shape
        covs = np.zeros((n_epochs, n_channels, n_channels))
        
        for i in range(n_epochs):
            # Compute covariance and normalize by trace
            cov = np.cov(X[i])
            covs[i] = cov / np.trace(cov)
        
        # Return mean covariance
        return np.mean(covs, axis=0)
    
    def _regularize_cov(self, cov: np.ndarray) -> np.ndarray:
        """Apply Tikhonov regularization to covariance matrix."""
        n = cov.shape[0]
        return cov + self.reg * np.trace(cov) * np.eye(n) / n
    
    def _compute_csp_filters(
        self,
        cov1: np.ndarray,
        cov2: np.ndarray
    ) -> np.ndarray:
        """
        Compute CSP spatial filters for binary classification.
        
        Args:
            cov1: Covariance matrix for class 1
            cov2: Covariance matrix for class 2
            
        Returns:
            Spatial filters, shape (n_channels, n_components)
        """
        # Regularize covariances
        cov1 = self._regularize_cov(cov1)
        cov2 = self._regularize_cov(cov2)
        
        # Composite covariance
        composite = cov1 + cov2
        
        # Solve generalized eigenvalue problem
        eigenvalues, eigenvectors = eigh(cov1, composite)
        
        # Sort by eigenvalue
        idx = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:, idx]
        
        # Select top and bottom components
        n_half = self.n_components // 2
        selected = np.concatenate([
            eigenvectors[:, :n_half],
            eigenvectors[:, -n_half:]
        ], axis=1)
        
        return selected
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'CSPExtractor':
        """
        Fit CSP filters to training data.
        
        For multi-class, computes OvR CSP filters.
        
        Args:
            X: EEG data, shape (n_epochs, n_channels, n_timepoints)
            y: Labels, shape (n_epochs,)
            
        Returns:
            self
        """
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        
        if n_classes == 2:
            # Binary case
            cov0 = self._compute_covariance(X[y == self.classes_[0]])
            cov1 = self._compute_covariance(X[y == self.classes_[1]])
            self.filters_[(0, 1)] = self._compute_csp_filters(cov0, cov1)
        else:
            # Multi-class: One-vs-Rest
            for i, cls in enumerate(self.classes_):
                mask_pos = (y == cls)
                mask_neg = ~mask_pos
                
                cov_pos = self._compute_covariance(X[mask_pos])
                cov_neg = self._compute_covariance(X[mask_neg])
                
                self.filters_[cls] = self._compute_csp_filters(cov_pos, cov_neg)
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply CSP spatial filtering and extract features.
        
        Args:
            X: EEG data, shape (n_epochs, n_channels, n_timepoints)
            
        Returns:
            CSP features, shape (n_epochs, n_features)
        """
        n_epochs = X.shape[0]
        features_list = []
        
        for key, filters in self.filters_.items():
            # Apply spatial filter
            filtered = np.array([filters.T @ x for x in X])  # (n_epochs, n_components, n_timepoints)
            
            # Compute variance (CSP features)
            var = np.var(filtered, axis=2)  # (n_epochs, n_components)
            
            # Normalize variance
            var = var / np.sum(var, axis=1, keepdims=True)
            
            # Log transform
            if self.log:
                var = np.log(var + 1e-10)
            
            features_list.append(var)
        
        return np.hstack(features_list)
    
    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(X, y).transform(X)


class FrequencyFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extract frequency-domain features from EEG signals.
    
    Computes Power Spectral Density (PSD) in predefined frequency bands.
    """
    
    MOTOR_BANDS = {
        'mu': (8, 12),
        'beta_low': (14, 20),
        'beta_high': (20, 30),
        'alpha': (8, 13)
    }
    
    def __init__(
        self,
        sampling_rate: float = 160.0,
        bands: Dict[str, Tuple[float, float]] = None,
        method: str = 'welch',
        relative: bool = True
    ):
        """
        Args:
            sampling_rate: EEG sampling rate in Hz
            bands: Frequency bands {name: (low, high)}
            method: PSD estimation method ('welch' or 'fft')
            relative: Compute relative band power
        """
        self.fs = sampling_rate
        self.bands = bands or self.MOTOR_BANDS
        self.method = method
        self.relative = relative
    
    def _compute_psd(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Power Spectral Density.
        
        Args:
            x: Signal, shape (n_timepoints,)
            
        Returns:
            frequencies, psd
        """
        if self.method == 'welch':
            nperseg = min(256, len(x))
            freqs, psd = signal.welch(x, fs=self.fs, nperseg=nperseg)
        else:  # FFT
            n = len(x)
            freqs = np.fft.rfftfreq(n, 1/self.fs)
            psd = np.abs(np.fft.rfft(x)) ** 2 / n
        
        return freqs, psd
    
    def _compute_band_power(
        self,
        freqs: np.ndarray,
        psd: np.ndarray,
        band: Tuple[float, float]
    ) -> float:
        """Compute power in a frequency band."""
        low, high = band
        mask = (freqs >= low) & (freqs <= high)
        return np.mean(psd[mask]) if np.any(mask) else 0.0
    
    def fit(self, X: np.ndarray, y=None) -> 'FrequencyFeatureExtractor':
        """Fit (no-op for this transformer)."""
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Extract frequency features from EEG data.
        
        Args:
            X: EEG data, shape (n_epochs, n_channels, n_timepoints)
            
        Returns:
            Frequency features, shape (n_epochs, n_channels * n_bands)
        """
        n_epochs, n_channels, _ = X.shape
        n_bands = len(self.bands)
        
        features = np.zeros((n_epochs, n_channels, n_bands))
        
        for epoch_idx in range(n_epochs):
            for ch_idx in range(n_channels):
                freqs, psd = self._compute_psd(X[epoch_idx, ch_idx])
                
                # Total power for relative calculation
                total_power = np.sum(psd) if self.relative else 1.0
                
                for band_idx, (band_name, band_range) in enumerate(self.bands.items()):
                    power = self._compute_band_power(freqs, psd, band_range)
                    features[epoch_idx, ch_idx, band_idx] = power / (total_power + 1e-10)
        
        # Reshape to (n_epochs, n_features)
        return features.reshape(n_epochs, -1)


class WaveletFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extract wavelet-based features from EEG signals.
    
    Uses Discrete Wavelet Transform (DWT) to capture
    time-frequency information at multiple scales.
    """
    
    def __init__(
        self,
        wavelet: str = 'db4',
        level: int = 4,
        features: List[str] = None
    ):
        """
        Args:
            wavelet: Wavelet name (e.g., 'db4', 'sym5', 'coif3')
            level: Decomposition level
            features: Features to compute ('energy', 'entropy', 'mean', 'std')
        """
        self.wavelet = wavelet
        self.level = level
        self.features = features or ['energy', 'entropy']
    
    def _compute_features(self, coeffs: List[np.ndarray]) -> np.ndarray:
        """Compute features from wavelet coefficients."""
        features = []
        
        for coeff in coeffs:
            if 'energy' in self.features:
                features.append(np.sum(coeff ** 2))
            if 'entropy' in self.features:
                # Normalized energy for entropy
                p = (coeff ** 2) / (np.sum(coeff ** 2) + 1e-10)
                p = p[p > 0]  # Avoid log(0)
                features.append(-np.sum(p * np.log2(p)))
            if 'mean' in self.features:
                features.append(np.mean(np.abs(coeff)))
            if 'std' in self.features:
                features.append(np.std(coeff))
        
        return np.array(features)
    
    def fit(self, X: np.ndarray, y=None) -> 'WaveletFeatureExtractor':
        """Fit (no-op)."""
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Extract wavelet features.
        
        Args:
            X: EEG data, shape (n_epochs, n_channels, n_timepoints)
            
        Returns:
            Wavelet features
        """
        n_epochs, n_channels, _ = X.shape
        
        # Compute features for first sample to get size
        coeffs = pywt.wavedec(X[0, 0], self.wavelet, level=self.level)
        n_features_per_channel = len(self._compute_features(coeffs))
        
        features = np.zeros((n_epochs, n_channels * n_features_per_channel))
        
        for epoch_idx in range(n_epochs):
            epoch_features = []
            for ch_idx in range(n_channels):
                coeffs = pywt.wavedec(X[epoch_idx, ch_idx], self.wavelet, level=self.level)
                ch_features = self._compute_features(coeffs)
                epoch_features.extend(ch_features)
            features[epoch_idx] = epoch_features
        
        return features


class HjorthParameterExtractor(BaseEstimator, TransformerMixin):
    """
    Extract Hjorth parameters: Activity, Mobility, Complexity.
    
    These time-domain features capture signal variance and
    frequency characteristics without explicit FFT.
    """
    
    def fit(self, X: np.ndarray, y=None) -> 'HjorthParameterExtractor':
        """Fit (no-op)."""
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Compute Hjorth parameters.
        
        Args:
            X: EEG data, shape (n_epochs, n_channels, n_timepoints)
            
        Returns:
            Hjorth parameters, shape (n_epochs, n_channels * 3)
        """
        n_epochs, n_channels, _ = X.shape
        features = np.zeros((n_epochs, n_channels, 3))
        
        for epoch_idx in range(n_epochs):
            for ch_idx in range(n_channels):
                x = X[epoch_idx, ch_idx]
                
                # First and second derivatives
                dx = np.diff(x)
                ddx = np.diff(dx)
                
                # Variances
                var_x = np.var(x)
                var_dx = np.var(dx)
                var_ddx = np.var(ddx)
                
                # Activity
                activity = var_x
                
                # Mobility
                mobility = np.sqrt(var_dx / (var_x + 1e-10))
                
                # Complexity
                mobility_dx = np.sqrt(var_ddx / (var_dx + 1e-10))
                complexity = mobility_dx / (mobility + 1e-10)
                
                features[epoch_idx, ch_idx] = [activity, mobility, complexity]
        
        return features.reshape(n_epochs, -1)


class StatisticalFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extract statistical features from EEG signals.
    
    Computes time-domain statistics for each channel.
    """
    
    def __init__(
        self,
        features: List[str] = None,
        n_segments: int = 4
    ):
        """
        Args:
            features: Statistics to compute
            n_segments: Number of time segments
        """
        self.features = features or ['mean', 'std', 'skew', 'kurtosis', 'max', 'min']
        self.n_segments = n_segments
    
    def fit(self, X: np.ndarray, y=None) -> 'StatisticalFeatureExtractor':
        """Fit (no-op)."""
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Compute statistical features.
        
        Args:
            X: EEG data, shape (n_epochs, n_channels, n_timepoints)
            
        Returns:
            Statistical features
        """
        from scipy import stats
        
        n_epochs, n_channels, n_timepoints = X.shape
        segment_size = n_timepoints // self.n_segments
        
        features_list = []
        
        for epoch_idx in range(n_epochs):
            epoch_features = []
            
            for ch_idx in range(n_channels):
                for seg_idx in range(self.n_segments):
                    start = seg_idx * segment_size
                    end = start + segment_size
                    segment = X[epoch_idx, ch_idx, start:end]
                    
                    seg_features = []
                    if 'mean' in self.features:
                        seg_features.append(np.mean(segment))
                    if 'std' in self.features:
                        seg_features.append(np.std(segment))
                    if 'skew' in self.features:
                        seg_features.append(stats.skew(segment))
                    if 'kurtosis' in self.features:
                        seg_features.append(stats.kurtosis(segment))
                    if 'max' in self.features:
                        seg_features.append(np.max(segment))
                    if 'min' in self.features:
                        seg_features.append(np.min(segment))
                    
                    epoch_features.extend(seg_features)
            
            features_list.append(epoch_features)
        
        return np.array(features_list)


class FeatureUnion:
    """
    Combine multiple feature extractors.
    """
    
    def __init__(self, extractors: List[Tuple[str, BaseEstimator]]):
        """
        Args:
            extractors: List of (name, extractor) tuples
        """
        self.extractors = extractors
    
    def fit(self, X: np.ndarray, y: np.ndarray = None) -> 'FeatureUnion':
        """Fit all extractors."""
        for name, extractor in self.extractors:
            if hasattr(extractor, 'fit'):
                extractor.fit(X, y)
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform and concatenate features."""
        features = []
        for name, extractor in self.extractors:
            feat = extractor.transform(X)
            features.append(feat)
        return np.hstack(features)
    
    def fit_transform(self, X: np.ndarray, y: np.ndarray = None) -> np.ndarray:
        """Fit and transform."""
        return self.fit(X, y).transform(X)


if __name__ == '__main__':
    from pathlib import Path
    
    # Load sample data
    data_root = Path(__file__).parent.parent.parent / '[Public] Dataset + Challenge Statement' / 'Dataset'
    X = np.load(data_root / 'Training' / 'X_train_1.npy')
    y = np.load(data_root / 'Training' / 'y_train_1.npy', allow_pickle=True)
    
    print(f"Data shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    
    # Encode labels
    label_map = {'left_hand': 0, 'right_hand': 1, 'both_hands': 2, 'both_feet': 3}
    y_encoded = np.array([label_map[str(l)] for l in y])
    
    # Test CSP
    print("\n--- CSP Features ---")
    csp = CSPExtractor(n_components=6)
    csp_features = csp.fit_transform(X, y_encoded)
    print(f"CSP features shape: {csp_features.shape}")
    
    # Test Frequency Features
    print("\n--- Frequency Features ---")
    freq_extractor = FrequencyFeatureExtractor()
    freq_features = freq_extractor.fit_transform(X)
    print(f"Frequency features shape: {freq_features.shape}")
    
    # Test Wavelet Features
    print("\n--- Wavelet Features ---")
    wavelet_extractor = WaveletFeatureExtractor()
    wavelet_features = wavelet_extractor.fit_transform(X)
    print(f"Wavelet features shape: {wavelet_features.shape}")
    
    # Test Hjorth Parameters
    print("\n--- Hjorth Parameters ---")
    hjorth_extractor = HjorthParameterExtractor()
    hjorth_features = hjorth_extractor.fit_transform(X)
    print(f"Hjorth features shape: {hjorth_features.shape}")
