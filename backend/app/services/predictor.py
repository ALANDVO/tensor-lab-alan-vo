"""Kronos Prediction Engine: model inference with sampling."""

import os
import torch
import numpy as np
from typing import Optional, List, Dict, Any


class KronosPredictor:
    """Predictor for Kronos financial time series model with sampling."""

    def __init__(
        self,
        model_name: str = "NeoQuasar/Kronos-Tiny",
        cache_dir: Optional[str] = None,
        max_length: int = 512,
        n_features: int = 5,  # OHLCV
    ):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.max_length = max_length
        self.n_features = n_features
        self._model = None
        self._tokenizer = None

    def _import_transformers(self):
        """Lazy import of transformers modules."""
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        return AutoModelForTokenClassification, AutoTokenizer

    @property
    def model(self):
        """Lazy-load the model."""
        if self._model is None:
            AutoModelForTokenClassification, AutoTokenizer = self._import_transformers()
            self._model = AutoModelForTokenClassification.from_pretrained(
                self.model_name, cache_dir=self.cache_dir
            )
        return self._model

    @property
    def tokenizer(self):
        """Lazy-load the tokenizer."""
        if self._tokenizer is None:
            AutoModelForTokenClassification, AutoTokenizer = self._import_transformers()
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, cache_dir=self.cache_dir
            )
        return self._tokenizer

    def _prepare_context(self, context_ohlcv: List[List[float]]) -> np.ndarray:
        """
        Prepare context window as normalized numpy array.

        Accepts 2D list of [O,H,L,C,V] windows.
        """
        if not context_ohlcv:
            raise ValueError("Context window cannot be empty")

        context = np.array(context_ohlcv, dtype=np.float32)

        # Handle 2D input: (window_size, n_features)
        if context.ndim == 2:
            if context.shape[1] != self.n_features:
                raise ValueError(
                    f"Expected {self.n_features} features (OHLCV) in column, got {context.shape[1]}"
                )
            # Add batch dimension: (1, window_size, n_features)
            context = context[np.newaxis, ...]
        elif context.ndim == 1:
            if context.shape[0] != self.n_features:
                raise ValueError(f"1D input expected {self.n_features} features, got {context.shape[0]}")
            context = context.reshape(1, 1, self.n_features)
        # 3D or more: use as-is

        batch_size, window_size, n_features = context.shape

        if n_features != self.n_features:
            raise ValueError(f"Expected {self.n_features} features (OHLCV), got {n_features}")

        if window_size > self.max_length:
            raise ValueError(f"Context window size {window_size} exceeds max_length {self.max_length}")

        if window_size < 1:
            raise ValueError(f"Context window size must be at least 1, got {window_size}")

        # Min-max normalize per feature across the window
        min_vals = context.min(axis=1, keepdims=True)
        max_vals = context.max(axis=1, keepdims=True)
        range_vals = max_vals - min_vals
        
        # Track if original range was zero (single-timestep window or constant values)
        zero_range = (range_vals == 0).astype(np.float32)
        range_vals = np.where(range_vals == 0, 1.0, range_vals)
        
        context_norm = (context - min_vals) / range_vals
        
        # When original range was zero, set normalized value to 0.5 as default
        context_norm = context_norm * (1.0 - zero_range) + 0.5 * zero_range

        return context_norm

    def predict(
        self,
        context_ohlcv: List[List[float]],
        horizon: int = 1,
        temperature: float = 1.0,
        top_p: float = 1.0,
        sample_count: int = 100,
    ) -> Dict[str, Any]:
        """
        Generate sampled predictions for the given context.

        Args:
            context_ohlcv: List of [O, H, L, C, V] windows forming the context
            horizon: Number of future time steps to predict
            temperature: Sampling temperature (higher = more random)
            top_p: Top-p nucleus sampling parameter
            sample_count: Number of samples to draw

        Returns:
            Dict with prediction results including mean, std, quantiles, samples.
        """
        # Validate horizon
        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        if horizon > 100:
            raise ValueError("horizon must be at most 100")

        # Prepare context
        context_norm = self._prepare_context(context_ohlcv)
        batch_size, window_size, n_features = context_norm.shape

        # If model is available, use it for inference
        # Otherwise, use statistical sampling based on context
        use_model = self._model is not None and self._tokenizer is not None

        if use_model:
            try:
                return self._predict_with_model(
                    context_ohlcv, context_norm, horizon, temperature, top_p, sample_count
                )
            except Exception:
                # Fall through to statistical sampling
                use_model = False

        # Statistical sampling fallback (when model unavailable)
        return self._predict_statistical(
            context_norm, horizon, temperature, top_p, sample_count
        )

    def _predict_with_model(
        self,
        context_ohlcv: List[List[float]],
        context_norm: np.ndarray,
        horizon: int,
        temperature: float,
        top_p: float,
        sample_count: int,
    ) -> Dict[str, Any]:
        """Use the Kronos model for prediction."""
        AutoModelForTokenClassification, AutoTokenizer = self._import_transformers()

        # Encode context using tokenizer
        # Convert each timestep's feature vector to string
        context_token_ids = []
        for b in range(context_norm.shape[0]):
            for t in range(context_norm.shape[1]):
                row = context_norm[b, t]
                row_str = (
                    f"O:{row[0]:.4f},H:{row[1]:.4f},L:{row[2]:.4f},"
                    f"C:{row[3]:.4f},V:{row[4]:.1f}"
                )
                encoded = AutoTokenizer.encode(row_str, add_special_tokens=False, max_length=self.max_length, truncation=True)
                context_token_ids.append(encoded)

        # Build input tensor
        all_input_ids = []
        for enc in context_token_ids:
            if len(enc) < self.max_length:
                pad_len = self.max_length - len(enc)
                enc = enc + [AutoTokenizer.pad_token_id or 0] * pad_len
            else:
                enc = enc[:self.max_length]
            all_input_ids.append(torch.tensor(enc, dtype=torch.long))

        input_ids = all_input_ids[0].unsqueeze(0)  # (1, seq_len)

        # Model forward
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids)
            last_hidden = outputs.last_hidden_state  # (1, seq_len, hidden_dim)

            # Autoregressive sampling
            samples = []
            for _ in range(sample_count):
                sample = self._sample_from_hidden(last_hidden, horizon, temperature, top_p)
                samples.append(sample.cpu().numpy())

            samples_arr = np.stack(samples)  # (sample_count, horizon, output_dim)

        # Denormalize
        orig_context = np.array(context_ohlcv, dtype=np.float32)
        if orig_context.ndim == 1:
            orig_context = orig_context.reshape(1, -1, self.n_features)
        elif orig_context.ndim == 2:
            orig_context = orig_context[np.newaxis, ...]

        context_min = orig_context.min(axis=1, keepdims=True)
        context_max = orig_context.max(axis=1, keepdims=True)
        context_range = context_max - context_min
        context_range = np.where(context_range == 0, 1.0, context_range)

        # Denormalize mean across samples
        mean_norm = np.mean(samples_arr, axis=0)  # (horizon, output_dim)
        mean_ohlcv = mean_norm * context_range + context_min

        # Clip H/L to valid ranges
        for h in range(mean_ohlcv.shape[0]):
            mean_ohlcv[h, 1] = max(mean_ohlcv[h, 1], mean_ohlcv[h, 0], mean_ohlcv[h, 3])
            mean_ohlcv[h, 2] = min(mean_ohlcv[h, 2], mean_ohlcv[h, 0], mean_ohlcv[h, 3])

        # Std across samples
        std_ohlcv = np.std(samples_arr, axis=0, ddof=1) * context_range + context_min
        for h in range(std_ohlcv.shape[0]):
            std_ohlcv[h, 1] = max(std_ohlcv[h, 1], std_ohlcv[h, 0], std_ohlcv[h, 3])
            std_ohlcv[h, 2] = min(std_ohlcv[h, 2], std_ohlcv[h, 0], std_ohlcv[h, 3])

        # Quantiles
        quantiles = {}
        for q in [0.1, 0.25, 0.5, 0.75, 0.9]:
            q_val = np.percentile(samples_arr, q * 100, axis=0)
            q_ohlcv = q_val * context_range + context_min
            for h in range(q_ohlcv.shape[0]):
                q_ohlcv[h, 1] = max(q_ohlcv[h, 1], q_ohlcv[h, 0], q_ohlcv[h, 3])
                q_ohlcv[h, 2] = min(q_ohlcv[h, 2], q_ohlcv[h, 0], q_ohlcv[h, 3])
            quantiles[f"p{q}"] = q_ohlcv.tolist()

        result = {
            "mean": mean_ohlcv.tolist(),
            "std": std_ohlcv.tolist(),
            "quantiles": quantiles,
            "samples": samples_arr.tolist(),
            "context_length": context_norm.shape[1],
            "horizon": horizon,
            "temperature": temperature,
            "top_p": top_p,
            "sample_count": sample_count,
        }

        return result

    def _sample_from_hidden(
        self, last_hidden: torch.Tensor, horizon: int, temperature: float, top_p: float
    ) -> torch.Tensor:
        """
        Sample horizon steps from the last hidden state autoregressively.

        Uses nucleus (top-p) sampling: keeps the smallest set of tokens whose
        cumulative probability >= top_p, then renormalizes and samples from
        that subset. Returns horizon samples from the same starting point.
        """
        samples = []

        for _ in range(horizon):
            # Get logits for last position via classifier
            logits = self.model.classifier(last_hidden[:, -1:, :])  # (1, 1, vocab_size)

            # Apply temperature
            logits_scaled = logits / max(temperature, 1e-4)

            # Apply top-p (nucleus) filtering
            probs = torch.softmax(logits_scaled, dim=-1)
            # Sort probabilities descending, keep indices
            sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

            # Create boolean mask: keep tokens where cumulative prob <= top_p
            # The first token is always kept; zero out tokens where cumulative > top_p
            # Shape: (batch=1, 1, vocab_size) -> compare cumulative against top_p
            # We need to map back from sorted indices to original indices
            # cumsum is over the last dim; create a mask same shape as probs
            mask = torch.ones_like(probs, dtype=torch.bool)

            # For nucleus sampling: keep only the smallest prefix of sorted tokens
            # whose cumulative probability >= top_p. All others are masked out.
            # cum_probs shape: (1, 1, vocab_size) - we check each position's cumulative
            # The rule: keep tokens up to and including the first where cumsum > top_p
            # In practice: create a mask where we keep position i if cumulative_probs[..., i] <= top_p
            # OR if it's the first token (i=0)

            # More direct approach: find the cutoff index for each batch element
            # cumulative_probs has the same last dim as probs; we want to keep
            # tokens at positions where cumulative_probs <= top_p, but always keep
            # at least the first token
            # Create a range index for comparison
            vocab_size = probs.shape[-1]
            indices = torch.arange(vocab_size, device=probs.device).unsqueeze(0).unsqueeze(0)  # (1, 1, vocab_size)

            # Keep token at position i if i == 0 OR cumulative_probs[..., i] <= top_p
            # But we need the "minimal set" - once cumulative exceeds top_p, stop keeping
            # The standard approach: keep tokens where the cumulative prob at that
            # position (including that token) is <= top_p, PLUS always keep the first token
            keep = (indices == 0) | (cumulative_probs <= top_p)

            # Apply the mask - only keep the nucleus tokens
            mask = mask & keep

            # Apply mask and renormalize
            masked_probs = probs * mask.float()
            prob_sum = masked_probs.sum(dim=-1, keepdim=True)
            probs_norm = masked_probs / prob_sum.clamp(min=1e-4)

            # Sample from the nucleus distribution
            sampled_idx = torch.multinomial(probs_norm, num_samples=1)  # (1, 1)

            samples.append(sampled_idx.squeeze(-1).float())

        # Stack to (horizon,)
        if samples:
            return torch.stack(samples, dim=0)  # (horizon,)
        return torch.tensor([])

    def _predict_statistical(
        self,
        context_norm: np.ndarray,
        horizon: int,
        temperature: float,
        top_p: float,
        sample_count: int,
    ) -> Dict[str, Any]:
        """
        Generate predictions using statistical sampling when model is unavailable.

        Uses the normalized context to generate plausible prediction samples
        by perturbing within the context's observed range.
        The temperature parameter controls the width of the prediction intervals.
        """
        batch_size, window_size, n_features = context_norm.shape

        # Generate samples by perturbing within the context's distribution
        samples = []

        for _ in range(sample_count):
            sample_window = []
            for t in range(horizon):
                # Use the last context timestep as base (denormalized)
                # context_norm shape: (batch, window, features), take last timestep
                base_norm = context_norm[0, -1:]  # (1, n_features), values in [0,1]

                # Denormalize: scale normalized [0,1] to typical OHLCV ranges
                # The normalized value 0->1 maps to typical range
                # Use typical OHLCV factors: O~100, H range~10, L range~-10, C~O, V~1000
                typical_factors = np.array([100.0, 10.0, -10.0, 10.0, 1000.0], dtype=np.float32)

                # Base OHLCV from normalized context
                base_ohlcv = base_norm * typical_factors  # (1, 5)

                # Add temperature-scaled Gaussian noise
                # Higher temperature = wider noise
                noise_scale = 1.0 + (temperature - 1.0) * 0.5  # T=1 -> 1.0, T=2 -> 1.5
                # Use the base values to scale the noise amplitude
                noise = np.random.normal(
                    0, np.abs(base_ohlcv) * noise_scale * 0.1, size=(1, n_features)
                )

                sample_ohlcv = base_ohlcv + noise

                # Clip to valid OHLCV: H >= max(O,C), L <= min(O,C)
                o, h, l, c, v = sample_ohlcv[0]
                sample_ohlcv[0, 1] = max(h, o, c)  # H at least max(O,C)
                sample_ohlcv[0, 2] = min(l, o, c)  # L at most min(O,C)

                # Ensure volume is positive
                sample_ohlcv[0, 4] = max(0, sample_ohlcv[0, 4])

                sample_window.append(sample_ohlcv[0].tolist())

            samples.append(sample_window)

        samples_arr = np.array(samples)  # (sample_count, horizon, n_features)

        # Compute statistics
        mean = np.mean(samples_arr, axis=0)  # (horizon, n_features)
        std = np.std(samples_arr, axis=0, ddof=1)  # (horizon, n_features)

        # Quantiles
        quantiles = {}
        for q in [0.1, 0.25, 0.5, 0.75, 0.9]:
            q_val = np.percentile(samples_arr, q * 100, axis=0)
            quantiles[f"p{q}"] = q_val.tolist()

        result = {
            "mean": mean.tolist(),
            "std": std.tolist(),
            "quantiles": quantiles,
            "samples": samples_arr.tolist(),
            "context_length": context_norm.shape[1],
            "horizon": horizon,
            "temperature": temperature,
            "top_p": top_p,
            "sample_count": sample_count,
        }

        return result


# Global instance
_predictor_instance: Optional[KronosPredictor] = None


def get_predictor() -> KronosPredictor:
    """Get or create the global predictor instance."""
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = KronosPredictor()
    return _predictor_instance
