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
    
    def _compute_epoch_covariances(self, X: np.ndarray) -> np.ndarray:
        """Compute trace-normalized covariance matrix for each epoch."""
        X_centered = X - np.mean(X, axis=-1, keepdims=True)
        covs = np.matmul(X_centered, np.swapaxes(X_centered, -1, -2))
        traces = np.trace(covs, axis1=-2, axis2=-1)
        safe_traces = np.where(traces > 0, traces, 1.0)
        return covs / safe_traces[:, None, None]

    def _compute_covariance(self, X: np.ndarray) -> np.ndarray:
        """
        Compute normalized covariance matrix.
        
        Args:
            X: EEG data, shape (n_epochs, n_channels, n_timepoints)
            
        Returns:
            Mean covariance matrix, shape (n_channels, n_channels)
        """
        return np.mean(self._compute_epoch_covariances(X), axis=0)
    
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
        self.filters_ = {}
        n_classes = len(self.classes_)
        epoch_covs = self._compute_epoch_covariances(X)

        if n_classes == 2:
            cov0 = np.mean(epoch_covs[y == self.classes_[0]], axis=0)
            cov1 = np.mean(epoch_covs[y == self.classes_[1]], axis=0)
            self.filters_[(0, 1)] = self._compute_csp_filters(cov0, cov1)
        else:
            # Multi-class: One-vs-Rest reusing single-pass per-epoch covariances
            total_sum = np.sum(epoch_covs, axis=0)
            n_total = len(epoch_covs)
            for cls in self.classes_:
                mask_pos = (y == cls)
                n_pos = int(np.sum(mask_pos))
                pos_sum = np.sum(epoch_covs[mask_pos], axis=0)
                cov_pos = pos_sum / n_pos
                cov_neg = (total_sum - pos_sum) / (n_total - n_pos)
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
            # Apply spatial filter in a single batched matrix multiply
            filtered = np.matmul(filters.T, X)  # (n_epochs, n_components, n_timepoints)
            
            # Compute variance (CSP features)
            var = np.var(filtered, axis=2)  # (n_epochs, n_components)
            
            # Normalize variance (guard against all-zero signal)
            var_sum = np.sum(var, axis=1, keepdims=True)
            var = var / np.where(var_sum > 0, var_sum, 1.0)
            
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
        n_epochs, n_channels, n_timepoints = X.shape
        n_bands = len(self.bands)

        if self.method == 'welch':
            nperseg = min(256, n_timepoints)
            freqs, psd = signal.welch(X, fs=self.fs, nperseg=nperseg, axis=-1)
        else:
            freqs = np.fft.rfftfreq(n_timepoints, 1.0 / self.fs)
            psd = np.abs(np.fft.rfft(X, axis=-1)) ** 2 / n_timepoints

        total_power = np.sum(psd, axis=-1) if self.relative else 1.0
        denom = total_power + 1e-10

        features = np.zeros((n_epochs, n_channels, n_bands), dtype=np.float64)
        for band_idx, (low, high) in enumerate(self.bands.values()):
            mask = (freqs >= low) & (freqs <= high)
            if np.any(mask):
                features[:, :, band_idx] = np.mean(psd[..., mask], axis=-1) / denom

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
        import pywt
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
        n_epochs = X.shape[0]
        dx = np.diff(X, axis=-1)
        ddx = np.diff(dx, axis=-1)

        var_x = np.var(X, axis=-1)
        var_dx = np.var(dx, axis=-1)
        var_ddx = np.var(ddx, axis=-1)

        activity = var_x
        mobility = np.sqrt(var_dx / (var_x + 1e-10))
        mobility_dx = np.sqrt(var_ddx / (var_dx + 1e-10))
        complexity = mobility_dx / (mobility + 1e-10)

        return np.stack([activity, mobility, complexity], axis=-1).reshape(n_epochs, -1)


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
        usable = segment_size * self.n_segments
        segments = X[:, :, :usable].reshape(n_epochs, n_channels, self.n_segments, segment_size)

        stat_arrays = []
        if 'mean' in self.features:
            stat_arrays.append(np.mean(segments, axis=-1))
        if 'std' in self.features:
            stat_arrays.append(np.std(segments, axis=-1))
        if 'skew' in self.features:
            stat_arrays.append(stats.skew(segments, axis=-1))
        if 'kurtosis' in self.features:
            stat_arrays.append(stats.kurtosis(segments, axis=-1))
        if 'max' in self.features:
            stat_arrays.append(np.max(segments, axis=-1))
        if 'min' in self.features:
            stat_arrays.append(np.min(segments, axis=-1))

        if not stat_arrays:
            return np.empty((n_epochs, 0), dtype=np.float64)

        return np.stack(stat_arrays, axis=-1).reshape(n_epochs, -1)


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
