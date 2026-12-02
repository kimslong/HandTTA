"""Align source statistics and teacher geometry on an unlabelled target stream."""

from contextlib import contextmanager
from math import isfinite

import numpy as np
import torch
from torch.nn import functional as F

from .hnet import DescriptorRegressor


def feature_vectors(feature):
    """Use one pooled feature vector per hand."""
    if feature is None:
        raise ValueError("Model did not return a feature readout")
    if feature.ndim == 3:
        feature = feature.mean(dim=1)
    if feature.ndim != 2:
        raise ValueError("Expected a B x D or B x T x D task feature")
    return feature.float()


def selected_parameters(model, path):
    names = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    named = dict(model.named_parameters())
    if not names or len(names) != len(set(names)) or not set(names) <= named.keys():
        raise ValueError("The parameter file must contain unique names from the parameters command")
    return [named[name] for name in names]


class OnlineAdapter:
    """Update selected parameters once per batch and predict with the RGB EMA model."""

    def __init__(self, model, config, statistics_metadata=None, descriptor=None):
        self.model = model.eval()
        self.readout = (statistics_metadata or {}).get("readout", model.default_readout)
        self.parameters = selected_parameters(model, config["parameters"])
        if any(not p.is_floating_point() for p in self.parameters):
            raise ValueError("Selected parameters must be floating point")
        self.feature_weight = float(config["feature_weight"])
        self.geometry_weight = float(config["geometry_weight"])
        self.decay = float(config["ema_decay"])
        lr = float(config["learning_rate"])
        if not all(isfinite(v) and v >= 0 for v in (self.feature_weight, self.geometry_weight)):
            raise ValueError("Loss weights must be finite and non-negative")
        if not (self.feature_weight or self.geometry_weight) or not (0 <= self.decay < 1):
            raise ValueError("Enable at least one objective and set EMA decay in [0, 1)")
        if not isfinite(lr) or lr <= 0:
            raise ValueError("Learning rate must be finite and positive")
        device = self.parameters[0].device
        self.geometry_terms = {}
        if self.geometry_weight:
            self.geometry_terms = config["geometry_terms"]
            valid = {"joints", "vertices", "crop_uv", "pose", "shape"}
            if (not set(self.geometry_terms) <= valid
                or not all(isfinite(v) and v >= 0 for v in self.geometry_terms.values())
                or not any(self.geometry_terms.values())):
                raise ValueError("Set non-negative weights for the supported geometry terms")
        self.statistics = None
        if self.feature_weight:
            self.variance_floor = float(config["variance_floor"])
            if not isfinite(self.variance_floor) or self.variance_floor <= 0:
                raise ValueError("Variance floor must be finite and positive")
            with np.load(config["statistics"], allow_pickle=False) as data:
                for key, value in (statistics_metadata or {}).items():
                    if key not in data or data[key].item() != value:
                        raise ValueError(f"The source statistics do not match {key}")
                self.statistics = tuple(torch.as_tensor(data[k], device=device, dtype=torch.float32)
                                        for k in ("mean", "basis", "variance"))
            mean, basis, variance = self.statistics
            if (mean.ndim != 1 or basis.ndim != 2 or variance.ndim != 1
                or basis.shape != (mean.numel(), variance.numel()) or not variance.numel()
                or not all(torch.isfinite(value).all() for value in self.statistics)
                or (variance < 0).any()):
                raise ValueError("Invalid source statistics")
        self.descriptor = descriptor
        self.hnet = None
        if "hnet" in config:
            if not self.geometry_weight or descriptor is None:
                raise ValueError("H-Net needs a geometry objective and the matching descriptor")
            ckpt = torch.load(config["hnet"], map_location="cpu", weights_only=True)
            self.hnet = DescriptorRegressor(**ckpt["model_config"])
            self.hnet.load_state_dict(ckpt["model_state"])
            self.hnet.to(device).eval().requires_grad_(False)
        self.model.requires_grad_(False)
        for parameter in self.parameters:
            parameter.requires_grad_(True)
        self.ema = [parameter.detach().clone() for parameter in self.parameters]
        self.optimiser = torch.optim.SGD(self.parameters, lr=lr)

    @contextmanager
    def _teacher_parameters(self):
        with torch.no_grad():
            student = [p.detach().clone() for p in self.parameters]
            try:
                for p, ema in zip(self.parameters, self.ema):
                    p.copy_(ema)
                yield
            finally:
                for p, value in zip(self.parameters, student):
                    p.copy_(value)

    def _feature_loss(self, feature):
        mean, basis, source_var = self.statistics
        feature = feature_vectors(feature)
        if feature.shape[1] != mean.numel():
            raise ValueError("The source statistics and the task feature have different widths")
        projected = (feature - mean) @ basis
        if len(projected) < 2:
            raise ValueError("Feature alignment needs at least two hands in a batch")
        target_mean = projected.mean(dim=0)
        target_var = projected.var(dim=0, unbiased=False).clamp_min(self.variance_floor)
        source_var = source_var.clamp_min(self.variance_floor)
        return (0.5 * ((target_var - source_var).square() / (source_var * target_var)
                       + target_mean.square() * (source_var.reciprocal() + target_var.reciprocal()))).mean()

    def _geometry_loss(self, student, teacher, confidence):
        per_hand = 0.0
        for key, weight in self.geometry_terms.items():
            if not weight:
                continue
            if key not in student or key not in teacher:
                raise ValueError(f"The selected backbone does not provide {key}")
            predicted, reference = student[key].float(), teacher[key].float()
            if key == "crop_uv":
                predicted, reference = predicted / self.model.resolution, reference / self.model.resolution
            if key == "joints":
                predicted, reference = predicted - predicted[:, :1], reference - reference[:, :1]
            delta = predicted - reference
            distance = delta.square() if key in {"pose", "shape"} else delta.abs()
            per_hand = per_hand + weight * distance.flatten(1).mean(dim=1)
        return (confidence * per_hand).mean()

    def step(self, rgb, teacher_rgb=None):
        if torch.is_inference_mode_enabled():
            raise RuntimeError("Run step outside torch.inference_mode")
        if teacher_rgb is not None and teacher_rgb.shape != rgb.shape:
            raise ValueError("RGB and teacher views must have the same shape")
        self.model.eval()
        teacher = None
        confidence = torch.ones(len(rgb), device=rgb.device)
        if self.geometry_weight:
            with self._teacher_parameters():
                teacher = self.model(rgb if teacher_rgb is None else teacher_rgb,
                                     readout=self.readout if self.hnet is not None else None)
                if self.hnet is not None:
                    decoded = self.descriptor(teacher)
                    predicted = self.hnet(feature_vectors(teacher.features))
                    if decoded.shape != predicted.shape:
                        raise ValueError("Teacher and H-Net descriptor shapes differ")
                    standardised = (decoded - self.hnet.descriptor_mean) / self.hnet.descriptor_scale
                    confidence = ((F.cosine_similarity(predicted, standardised) + 1) / 2).clamp(0, 1)
        self.optimiser.zero_grad(set_to_none=True)
        try:
            with torch.enable_grad():
                student = self.model(rgb, readout=self.readout if self.feature_weight else None)
                loss = 0.0
                if self.feature_weight:
                    loss = loss + self.feature_weight * self._feature_loss(student.features)
                if teacher is not None:
                    loss = loss + self.geometry_weight * self._geometry_loss(student.geometry(), teacher.geometry(), confidence)
                if not torch.isfinite(loss):
                    raise FloatingPointError("The adaptation loss is non-finite")
                if not loss.requires_grad:
                    raise RuntimeError("The loss is disconnected from the selected parameters")
                loss.backward()
                gradients = [p.grad for p in self.parameters if p.grad is not None]
                if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                    raise FloatingPointError("Adaptation received missing or non-finite gradients")
                self.optimiser.step()
        finally:
            self.optimiser.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, ema in zip(self.parameters, self.ema):
                ema.lerp_(p, 1 - self.decay)
        return self.predict(rgb)

    def predict(self, rgb):
        """Predict from original RGB with the current EMA weights."""
        with self._teacher_parameters():
            return self.model(rgb)
