"""Torch S4 backend. The validation labels never enter the KD objective."""
import hashlib
import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from .torch import TorchBackend, _check_logits


def kd_loss(teacher, student):
    target = F.log_softmax(teacher.detach() / 3., dim=-1)
    predicted = F.log_softmax(student / 3., dim=-1)
    return (target.exp() * (target - predicted)).sum(dim=-1).mean() * 9.


@torch.no_grad()
def adam_step(parameters, moments, step):
    """Keras-style epsilon on the uncorrected second moment."""
    alpha = .001 * math.sqrt(1 - .999**step) / (1 - .9**step)
    for p, (m, v) in zip(parameters, moments, strict=True):
        g = p.grad
        if g is None or not torch.isfinite(g).all():
            raise ValueError("missing or nonfinite gradient")
        m.lerp_(g, .1)
        v.mul_(.999).addcmul_(g, g, value=.001)
        if not torch.isfinite(v).all():
            raise ValueError("nonfinite Adam moment")
        p.addcdiv_(m, v.sqrt().add_(1e-7), value=-alpha)


class TorchS4(TorchBackend):
    def __init__(self, kd_inputs, validation_inputs, validation_labels, *,
                 device="cpu", buffers="reject"):
        super().__init__(device)
        if self.device.type not in ("cpu", "cuda") or buffers not in ("reject", "source"):
            raise ValueError("unsupported device or buffer policy")
        self.buffers = buffers
        for data in (kd_inputs, validation_inputs):
            if (not torch.is_tensor(data) or data.ndim < 2 or not data.numel()
                    or data.dtype != torch.float32 or not torch.isfinite(data).all()):
                raise ValueError("expected finite nonempty FP32 input tensors")
        if (not torch.is_tensor(validation_labels) or validation_labels.dtype != torch.long
                or validation_labels.shape != (len(validation_inputs),)
                or kd_inputs.shape[1:] != validation_inputs.shape[1:]):
            raise ValueError("incompatible validation data")
        self.kd = kd_inputs.detach().to(self.device, copy=True)
        self.kd_size = len(self.kd)
        self.validation = validation_inputs.detach().to(self.device, copy=True)
        self.labels = validation_labels.to(self.device, copy=True)

    def describe(self, state):
        fields = tuple(super().describe(state))
        if any(f.role == "parameter" and f.dtype != "torch.float32" for f in fields):
            raise TypeError("S4 requires FP32 parameters")
        if self.buffers == "reject" and any(True for _ in state.buffers()):
            raise ValueError("explicit buffer policy required")
        if set(dict(state.named_buffers())) - set(state.state_dict()):
            raise ValueError("nonpersistent buffers unsupported")
        return fields

    def digest(self, model):
        self.describe(model)
        h = hashlib.sha256()
        for name, t in sorted(model.state_dict().items()):
            data = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            header = json.dumps([name, str(t.dtype), list(t.shape), data.nbytes]).encode()
            h.update(len(header).to_bytes(8, "big"))
            h.update(header)
            h.update(data)
        return h.hexdigest()

    @torch.no_grad()
    def weighted_mean(self, source, updates):
        def signature(module):
            return [(k, type(m), m.extra_repr()) for k, m in module.named_modules()]
        if any(signature(m) != signature(source) for m, _ in updates):
            raise ValueError("within-source model mismatch")
        out = self.clone(source).to(self.device)
        total = sum(n for _, n in updates)
        for name, param in out.named_parameters():
            acc = torch.zeros_like(param, dtype=torch.float64)
            for module, n in updates:
                acc.add_(module.get_parameter(name).to(self.device, torch.float64),
                         alpha=n / total)
            param.copy_(acc)
        self.describe(out)
        return out

    @torch.no_grad()
    def confusion(self, model, classes):
        if (self.labels < 0).any() or (self.labels >= classes).any():
            raise ValueError("validation class outside class order")
        evaluator = self.clone(model).to(self.device).eval()
        predictions = []
        for x in self.validation.split(256):
            logits = _check_logits(evaluator(x.clone()), len(x), classes)
            if logits.dtype != torch.float32:
                raise TypeError("expected FP32 logits")
            predictions.append(logits.argmax(1))
        index = classes * self.labels + torch.cat(predictions)
        counts = torch.bincount(index, minlength=classes**2)
        return tuple(map(tuple, counts.view(classes, classes).tolist()))

    def train_candidate(self, student, teacher, classes, seed):
        devices = [self.kd.device.index] if self.kd.is_cuda else []
        with torch.random.fork_rng(devices=devices), torch.enable_grad():
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(self.kd.device):
                    torch.cuda.manual_seed(seed)
            return self._fit(student, teacher, classes, seed)

    def _fit(self, student, teacher, classes, seed):
        teacher.eval()
        original_modes = [(m, m.training) for m in student.modules()]
        student.train()
        params = [p for p in student.parameters() if p.requires_grad]
        if not params:
            raise ValueError("no trainable student parameters")
        moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in params]
        rng = np.random.Generator(np.random.PCG64(seed))
        order_hash = hashlib.sha256()
        step, losses = 0, []
        for _ in range(3):
            order = rng.permutation(self.kd_size)
            order_hash.update(order.astype("<i8").tobytes())
            total = 0.
            for idx in torch.as_tensor(order, device=self.device).split(256):
                x = self.kd.index_select(0, idx)
                with torch.no_grad():
                    logits = _check_logits(teacher(x.clone()), len(x), classes)
                student.zero_grad(set_to_none=True)
                prediction = _check_logits(student(x), len(x), classes)
                if logits.dtype != torch.float32 or prediction.dtype != torch.float32:
                    raise TypeError("expected FP32 logits")
                loss = kd_loss(logits, prediction)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite KD loss")
                loss.backward()
                step += 1
                adam_step(params, moments, step)
                total += loss.item() * len(x)
            losses.append(total / self.kd_size)
        student.zero_grad(set_to_none=True)
        for module, mode in original_modes:
            module.training = mode
        self.describe(student)
        return seed, step, tuple(losses), order_hash.hexdigest()
