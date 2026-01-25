"""
EEG Preprocessing Pipeline for Motor Movement Classification

Implements comprehensive signal preprocessing including:
- Bandpass filtering
- Notch filtering (powerline)
- Normalization (z-score, min-max)
- Baseline correction using eyes-open/closed recordings
- Artifact rejection
"""

import numpy as np
from scipy import signal
from scipy.signal import butter, filtfilt, iirnotch
from typing import Tuple, Optional, Dict, List
import warnings


class EEGPreprocessor:
    """
    Comprehensive EEG preprocessing pipeline.
    
    Applies bandpass filtering, normalization, and optional
    baseline correction to raw EEG signals.
    """
    
    def __init__(
        self,
        sampling_rate: float = 160.0,
        lowcut: float = 0.5,
        highcut: float = 50.0,
        notch_freq: float = 60.0,  # Power line frequency (60Hz US, 50Hz EU)
        normalize_method: str = 'zscore',
        artifact_threshold: float = 100.0  # µV
    ):
        """
        Args:
            sampling_rate: EEG sampling rate in Hz
            lowcut: Low cutoff frequency for bandpass filter
            highcut: High cutoff frequency for bandpass filter
            notch_freq: Notch filter frequency (power line)
            normalize_method: 'zscore', 'minmax', or None
            artifact_threshold: Threshold for artifact rejection in µV
        """
        self.fs = sampling_rate
        self.lowcut = lowcut
        self.highcut = highcut
        self.notch_freq = notch_freq
        self.normalize_method = normalize_method
        self.artifact_threshold = artifact_threshold
        
        # Pre-compute filter coefficients
        self._compute_filter_coefficients()
    
    def _compute_filter_coefficients(self):
        """Pre-compute filter coefficients for efficiency."""
        # Bandpass filter (4th order Butterworth)
        nyq = 0.5 * self.fs
        low = self.lowcut / nyq
        high = self.highcut / nyq
        self.b_band, self.a_band = butter(4, [low, high], btype='band')
        
        # Notch filter (Q factor = 30)
        self.b_notch, self.a_notch = iirnotch(self.notch_freq, 30.0, self.fs)
    
    def bandpass_filter(self, data: np.ndarray) -> np.ndarray:
        """
        Apply bandpass filter to EEG data.
        
        Args:
            data: EEG data, shape (n_channels, n_timepoints) or (n_epochs, n_channels, n_timepoints)
            
        Returns:
            Filtered data, same shape as input
        """
        # Handle both 2D and 3D inputs
        if data.ndim == 2:
            return filtfilt(self.b_band, self.a_band, data, axis=1)
        elif data.ndim == 3:
            return filtfilt(self.b_band, self.a_band, data, axis=2)
        else:
            raise ValueError(f"Expected 2D or 3D input, got {data.ndim}D")
    
    def notch_filter(self, data: np.ndarray) -> np.ndarray:
        """
        Apply notch filter to remove power line interference.
        
        Args:
            data: EEG data
            
        Returns:
            Filtered data
        """
        if data.ndim == 2:
            return filtfilt(self.b_notch, self.a_notch, data, axis=1)
        elif data.ndim == 3:
            return filtfilt(self.b_notch, self.a_notch, data, axis=2)
        else:
            raise ValueError(f"Expected 2D or 3D input, got {data.ndim}D")
    
    def normalize(self, data: np.ndarray, method: str = None) -> np.ndarray:
        """
        Normalize EEG data.
        
        Args:
            data: EEG data
            method: Normalization method ('zscore', 'minmax', or None)
            
        Returns:
            Normalized data
        """
        method = method or self.normalize_method
        
        if method is None or method == 'none':
            return data
        
        if method == 'zscore':
            # Z-score normalization per channel
            if data.ndim == 2:
                mean = np.mean(data, axis=1, keepdims=True)
                std = np.std(data, axis=1, keepdims=True)
            else:  # 3D
                mean = np.mean(data, axis=2, keepdims=True)
                std = np.std(data, axis=2, keepdims=True)
            
            # Avoid division by zero
            std = np.where(std == 0, 1, std)
            return (data - mean) / std
        
        elif method == 'minmax':
            # Min-max normalization to [-1, 1]
            if data.ndim == 2:
                data_min = np.min(data, axis=1, keepdims=True)
                data_max = np.max(data, axis=1, keepdims=True)
            else:
                data_min = np.min(data, axis=2, keepdims=True)
                data_max = np.max(data, axis=2, keepdims=True)
            
            data_range = data_max - data_min
            data_range = np.where(data_range == 0, 1, data_range)
            return 2 * (data - data_min) / data_range - 1
        
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    def detect_artifacts(self, data: np.ndarray) -> np.ndarray:
        """
        Detect epochs with artifacts.
        
        Args:
            data: EEG data, shape (n_epochs, n_channels, n_timepoints)
            
        Returns:
            Boolean mask, True for clean epochs
        """
        if data.ndim != 3:
            raise ValueError("Expected 3D input for artifact detection")
        
        # Check for amplitude exceeding threshold
        max_amp = np.max(np.abs(data), axis=(1, 2))
        clean_mask = max_amp < self.artifact_threshold
        
        return clean_mask
    
    def baseline_correct(
        self,
        data: np.ndarray,
        baseline_open: np.ndarray = None,
        baseline_closed: np.ndarray = None
    ) -> np.ndarray:
        """
        Apply baseline correction using resting state recordings.
        
        Uses the mean of eyes-open and eyes-closed baselines
        to compute channel-wise means for correction.
        
        Args:
            data: EEG data to correct
            baseline_open: Eyes-open baseline recording
            baseline_closed: Eyes-closed baseline recording
            
        Returns:
            Baseline-corrected data
        """
        baselines = []
        if baseline_open is not None:
            baselines.append(baseline_open)
        if baseline_closed is not None:
            baselines.append(baseline_closed)
        
        if not baselines:
            return data
        
        # Compute mean baseline across all available recordings
        combined = np.concatenate(baselines, axis=-1) if baselines[0].ndim == 2 else baselines[0]
        channel_means = np.mean(combined, axis=-1, keepdims=True)
        
        # Subtract baseline
        if data.ndim == 2:
            return data - channel_means
        else:
            return data - channel_means[np.newaxis, :, :]
    
    def process(
        self,
        data: np.ndarray,
        baseline_open: np.ndarray = None,
        baseline_closed: np.ndarray = None,
        apply_bandpass: bool = True,
        apply_notch: bool = True,
        apply_normalize: bool = True,
        apply_baseline_correction: bool = False
    ) -> np.ndarray:
        """
        Apply full preprocessing pipeline.
        
        Args:
            data: Raw EEG data
            baseline_open: Eyes-open baseline (optional)
            baseline_closed: Eyes-closed baseline (optional)
            apply_bandpass: Apply bandpass filter
            apply_notch: Apply notch filter
            apply_normalize: Apply normalization
            apply_baseline_correction: Apply baseline correction
            
        Returns:
            Preprocessed data
        """
        processed = data.copy().astype(np.float32)
        
        # Apply baseline correction first
        if apply_baseline_correction:
            processed = self.baseline_correct(processed, baseline_open, baseline_closed)
        
        # Apply notch filter
        if apply_notch:
            processed = self.notch_filter(processed)
        
        # Apply bandpass filter
        if apply_bandpass:
            processed = self.bandpass_filter(processed)
        
        # Normalize
        if apply_normalize:
            processed = self.normalize(processed)
        
        return processed


class BandExtractor:
    """
    Extract frequency band-specific signals from EEG data.
    
    Essential for motor imagery classification as mu (8-12 Hz) and
    beta (14-30 Hz) rhythms are the key discriminative features.
    """
    
    STANDARD_BANDS = {
        'delta': (0.5, 4),
        'theta': (4, 8),
        'alpha': (8, 13),
        'mu': (8, 12),
        'beta': (14, 30),
        'gamma': (30, 50)
    }
    
    def __init__(
        self,
        sampling_rate: float = 160.0,
        bands: Dict[str, Tuple[float, float]] = None
    ):
        """
        Args:
            sampling_rate: EEG sampling rate in Hz
            bands: Dictionary of {band_name: (low_freq, high_freq)}
        """
        self.fs = sampling_rate
        self.bands = bands or self.STANDARD_BANDS
        self._compute_filters()
    
    def _compute_filters(self):
        """Pre-compute bandpass filters for each band."""
        self.filters = {}
        nyq = 0.5 * self.fs
        
        for band_name, (low, high) in self.bands.items():
            # Ensure frequencies are valid
            low_norm = max(low / nyq, 0.001)
            high_norm = min(high / nyq, 0.999)
            
            if low_norm >= high_norm:
                warnings.warn(f"Invalid band {band_name}: ({low}, {high}) Hz")
                continue
            
            b, a = butter(4, [low_norm, high_norm], btype='band')
            self.filters[band_name] = (b, a)
    
    def extract_band(self, data: np.ndarray, band_name: str) -> np.ndarray:
        """
        Extract a specific frequency band from EEG data.
        
        Args:
            data: EEG data
            band_name: Name of the frequency band
            
        Returns:
            Filtered data for the specified band
        """
        if band_name not in self.filters:
            raise ValueError(f"Unknown band: {band_name}")
        
        b, a = self.filters[band_name]
        axis = 1 if data.ndim == 2 else 2
        return filtfilt(b, a, data, axis=axis)
    
    def extract_all_bands(self, data: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract all frequency bands from EEG data.
        
        Args:
            data: EEG data
            
        Returns:
            Dictionary of {band_name: filtered_data}
        """
        return {band: self.extract_band(data, band) for band in self.filters}
    
    def compute_band_power(
        self,
        data: np.ndarray,
        band_name: str = None,
        relative: bool = False
    ) -> np.ndarray:
        """
        Compute power in a frequency band.
        
        Args:
            data: EEG data
            band_name: Specific band or None for all bands
            relative: Compute relative power (ratio to total)
            
        Returns:
            Band power array
        """
        if band_name is not None:
            band_data = self.extract_band(data, band_name)
            power = np.mean(band_data ** 2, axis=-1)
            
            if relative:
                total_power = np.mean(data ** 2, axis=-1)
                power = power / (total_power + 1e-10)
            
            return power
        else:
            powers = {}
            total_power = np.mean(data ** 2, axis=-1) if relative else None
            
            for band in self.filters:
                band_data = self.extract_band(data, band)
                power = np.mean(band_data ** 2, axis=-1)
                
                if relative:
                    power = power / (total_power + 1e-10)
                
                powers[band] = power
            
            return powers


class ERDERSComputer:
    """
    Compute Event-Related Desynchronization/Synchronization.
    
    ERD/ERS in mu and beta bands are the primary neural signatures
    of motor movement and imagery.
    """
    
    def __init__(
        self,
        sampling_rate: float = 160.0,
        baseline_period: Tuple[float, float] = (0, 0.5),  # First 0.5 seconds
        mu_band: Tuple[float, float] = (8, 12),
        beta_band: Tuple[float, float] = (14, 30)
    ):
        """
        Args:
            sampling_rate: Sampling rate in Hz
            baseline_period: Time period for baseline (in seconds)
            mu_band: Mu rhythm frequency band
            beta_band: Beta rhythm frequency band
        """
        self.fs = sampling_rate
        self.baseline_start = int(baseline_period[0] * sampling_rate)
        self.baseline_end = int(baseline_period[1] * sampling_rate)
        
        self.band_extractor = BandExtractor(
            sampling_rate=sampling_rate,
            bands={'mu': mu_band, 'beta': beta_band}
        )
    
    def compute_erd_ers(
        self,
        data: np.ndarray,
        band: str = 'mu'
    ) -> np.ndarray:
        """
        Compute ERD/ERS values.
        
        ERD/ERS = (signal_power - baseline_power) / baseline_power * 100
        
        Negative values indicate desynchronization (ERD).
        Positive values indicate synchronization (ERS).
        
        Args:
            data: EEG data, shape (n_epochs, n_channels, n_timepoints)
            band: 'mu' or 'beta'
            
        Returns:
            ERD/ERS values, shape (n_epochs, n_channels, n_timepoints)
        """
        # Extract band-limited signal
        band_data = self.band_extractor.extract_band(data, band)
        
        # Compute instantaneous power (squared amplitude)
        power = band_data ** 2
        
        # Compute baseline power
        baseline_power = np.mean(
            power[:, :, self.baseline_start:self.baseline_end],
            axis=2,
            keepdims=True
        )
        
        # Avoid division by zero
        baseline_power = np.maximum(baseline_power, 1e-10)
        
        # Compute ERD/ERS
        erd_ers = (power - baseline_power) / baseline_power * 100
        
        return erd_ers
    
    def compute_erd_ers_features(
        self,
        data: np.ndarray,
        n_time_windows: int = 4
    ) -> np.ndarray:
        """
        Compute ERD/ERS features for classification.
        
        Divides the epoch into time windows and computes mean ERD/ERS
        for mu and beta bands in each window.
        
        Args:
            data: EEG data, shape (n_epochs, n_channels, n_timepoints)
            n_time_windows: Number of time windows
            
        Returns:
            Features, shape (n_epochs, n_channels, n_time_windows, 2)
        """
        n_epochs, n_channels, n_timepoints = data.shape
        window_size = n_timepoints // n_time_windows
        
        features = np.zeros((n_epochs, n_channels, n_time_windows, 2))
        
        for i, band in enumerate(['mu', 'beta']):
            erd_ers = self.compute_erd_ers(data, band)
            
            for w in range(n_time_windows):
                start = w * window_size
                end = start + window_size
                features[:, :, w, i] = np.mean(erd_ers[:, :, start:end], axis=2)
        
        return features


if __name__ == '__main__':
    # Test preprocessing pipeline
    from pathlib import Path
    
    # Load sample data
    data_root = Path(__file__).parent.parent.parent / '[Public] Dataset + Challenge Statement' / 'Dataset'
    X = np.load(data_root / 'Training' / 'X_train_1.npy')
    
    print(f"Raw data shape: {X.shape}")
    print(f"Raw data range: [{X.min():.2f}, {X.max():.2f}]")
    
    # Test preprocessor
    preprocessor = EEGPreprocessor()
    X_processed = preprocessor.process(X)
    
    print(f"Processed data shape: {X_processed.shape}")
    print(f"Processed data range: [{X_processed.min():.2f}, {X_processed.max():.2f}]")
    
    # Test band extraction
    band_extractor = BandExtractor()
    mu_power = band_extractor.compute_band_power(X_processed, 'mu')
    beta_power = band_extractor.compute_band_power(X_processed, 'beta')
    
    print(f"Mu power shape: {mu_power.shape}")
    print(f"Beta power shape: {beta_power.shape}")
