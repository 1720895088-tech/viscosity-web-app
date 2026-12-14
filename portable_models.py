"""NumPy inference for the frozen PositiveBP and ExtraTrees model weights."""

import numpy as np


BP_FEATURES = ("SiO2", "Al2O3", "CaO", "Fe2O3", "MgO", "K2O", "Na2O", "Si_AI", "shearrate", "T")
TCV_FEATURES = ("SiO2", "Al2O3", "Fe2O3", "CaO", "MgO", "K2O", "Na2O", "Si/Al")


def _inputs(data, feature_names, dtype):
    if hasattr(data, "columns") and tuple(data.columns) != feature_names:
        raise ValueError(f"Expected these input columns in order: {', '.join(feature_names)}")
    values = np.array(data, dtype=dtype, copy=True)
    if values.ndim != 2 or values.shape[1] != len(feature_names):
        raise ValueError(f"Expected one row per sample and {len(feature_names)} feature columns.")
    if not np.isfinite(values).all():
        raise ValueError("Prediction inputs must be finite.")
    return values


class _PositiveBP:
    def __init__(self, features, mean, scale, layers, target_scale):
        self.feature_names_in_ = features
        self._mean = mean
        self._scale = scale
        self._layers = layers
        self._target_scale = target_scale

    def predict(self, data):
        x = _inputs(data, self.feature_names_in_, np.float64)
        shear = self.feature_names_in_.index("shearrate")
        if (x[:, shear] < 0).any():
            raise ValueError("Shear rate must be non-negative.")
        x[:, shear] = np.log1p(x[:, shear])
        x = (x - self._mean) / self._scale
        for weights, bias in self._layers[:-1]:
            x = np.tanh(x @ weights + bias)
        weights, bias = self._layers[-1]
        return np.logaddexp(0.0, (x @ weights + bias).ravel()) * self._target_scale


def load_positive_bp(path):
    """Load only numeric arrays exported from the fitted PositiveBP checkpoint."""
    with np.load(path, allow_pickle=False) as archive:
        features = tuple(archive["feature_names"].tolist())
        sizes = tuple(archive["sizes"].tolist())
        theta = archive["theta"]
        mean = archive["mean"]
        scale = archive["scale"]
        target_scale = float(archive["target_scale"].item())
    if features != BP_FEATURES or sizes != (len(BP_FEATURES), 32, 16, 1):
        raise ValueError("PositiveBP artifact has an unexpected feature schema or architecture.")
    if mean.shape != (sizes[0],) or scale.shape != mean.shape:
        raise ValueError("PositiveBP artifact has invalid scaler dimensions.")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("PositiveBP artifact has invalid scaler values.")
    if not np.isfinite(target_scale) or target_scale <= 0:
        raise ValueError("PositiveBP artifact has an invalid viscosity scale.")
    expected_weights = sum((width + 1) * units for width, units in zip(sizes, sizes[1:]))
    if theta.shape != (expected_weights,) or not np.isfinite(theta).all():
        raise ValueError("PositiveBP artifact has invalid weights.")

    layers = []
    offset = 0
    for width, units in zip(sizes, sizes[1:]):
        end = offset + width * units
        layers.append((theta[offset:end].reshape(width, units), theta[end:end + units]))
        offset = end + units
    return _PositiveBP(features, mean, scale, layers, target_scale)


class _ExtraTrees:
    def __init__(self, features, roots, left, right, split_features, thresholds, values):
        self.feature_names_in_ = features
        self._roots = roots
        self._left = left
        self._right = right
        self._split_features = split_features
        self._thresholds = thresholds
        self._values = values

    def predict(self, data):
        # scikit-learn's tree estimator first converts features to float32.
        x = _inputs(data, self.feature_names_in_, np.float32).astype(np.float64)
        node = np.broadcast_to(self._roots, (len(x), len(self._roots))).copy()
        while True:
            rows, tree_columns = np.nonzero(self._left[node] >= 0)
            if not len(rows):
                break
            active = node[rows, tree_columns]
            go_left = x[rows, self._split_features[active]] <= self._thresholds[active]
            node[rows, tree_columns] = np.where(go_left, self._left[active], self._right[active])
        # Keep the sum in stored tree order, matching single-threaded ExtraTrees.
        return np.cumsum(self._values[node], axis=1)[:, -1] / len(self._roots)


def load_critical_temperature(path):
    """Load the frozen ExtraTrees forest without unpickling scikit-learn objects."""
    with np.load(path, allow_pickle=False) as archive:
        features = tuple(archive["feature_names"].tolist())
        roots = archive["roots"]
        left = archive["left"]
        right = archive["right"]
        split_features = archive["split_features"]
        thresholds = archive["thresholds"]
        values = archive["values"]

    if features != TCV_FEATURES:
        raise ValueError("ExtraTrees artifact has an unexpected feature schema.")
    if values.ndim != 1 or not len(values) or any(
        arr.shape != values.shape for arr in (left, right, split_features, thresholds)
    ):
        raise ValueError("ExtraTrees artifact has inconsistent node dimensions.")
    if any(arr.dtype.kind != "i" for arr in (roots, left, right, split_features)):
        raise ValueError("ExtraTrees artifact has non-integer node indices.")
    if roots.ndim != 1 or not len(roots) or roots[0] != 0 or roots[-1] >= len(values) or (np.diff(roots) <= 0).any():
        raise ValueError("ExtraTrees artifact has invalid root indices.")
    if not np.isfinite(thresholds).all() or not np.isfinite(values).all():
        raise ValueError("ExtraTrees artifact has non-finite thresholds or predictions.")

    branches = np.flatnonzero(left != -1)
    ends = np.r_[roots[1:], len(values)]
    branch_ends = ends[np.searchsorted(ends, branches, side="right")]
    for children in (left[branches], right[branches]):
        if (children <= branches).any() or (children >= branch_ends).any():
            raise ValueError("ExtraTrees artifact has an invalid child index.")
    if (right[left == -1] != -1).any() or ((split_features[branches] < 0) | (split_features[branches] >= len(features))).any():
        raise ValueError("ExtraTrees artifact has invalid leaves or split features.")
    return _ExtraTrees(features, roots, left, right, split_features, thresholds, values)
