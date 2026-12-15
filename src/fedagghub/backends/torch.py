"""Optional PyTorch adapter for trusted, in-memory classification modules."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from ..core import FieldSpec
from ..feddf import Initialisation


def _check_logits(logits, size, classes):
    if (not isinstance(logits, torch.Tensor) or logits.shape != (size, classes)
            or not logits.is_floating_point() or not torch.isfinite(logits).all()):
        raise ValueError("expected finite floating logits of shape [batch, classes]")
    return logits


class TorchBackend:
    def __init__(self, device="cpu"):
        self.device = torch.device(device)

    def describe(self, state):
        if not isinstance(state, nn.Module):
            raise TypeError("expected a torch.nn.Module")
        names = set(dict(state.named_parameters(remove_duplicate=False)))
        for name, value in state.state_dict().items():
            if not isinstance(value, torch.Tensor) or value.is_complex():
                raise TypeError("expected real tensor state")
            if not torch.isfinite(value).all():
                raise ValueError("non-finite model state")
            yield FieldSpec(name, tuple(value.shape), str(value.dtype),
                            "parameter" if name in names else "buffer")

    def clone(self, state):
        return deepcopy(state)

    @torch.no_grad()
    def initialise(self, source, uploads, config):
        signature = [(name, type(m)) for name, m in source.named_modules()]
        if any([(name, type(m)) for name, m in u.state.named_modules()] != signature
               for u in uploads):
            raise ValueError("incompatible modules within a prototype")
        student = source.to(self.device)
        if not any(True for _ in student.parameters()):
            raise ValueError("student requires trainable parameters")
        counts = [1 if config.initialisation is Initialisation.OFFICIAL
                  else u.sample_count for u in uploads]
        total = sum(counts)
        states = [item.state.state_dict() for item in uploads]
        for name, param in student.named_parameters():
            if param.dtype not in (torch.float32, torch.float64):
                raise TypeError("FedDF supports float32 and float64 parameters")
            param.zero_()
            for state, count in zip(states, counts):
                param.add_(state[name].to(self.device) * (count / total))
        # Reference ModuleState copies parameters into the last client template.
        for name, buf in student.named_buffers():
            if name in states[-1]:
                buf.copy_(states[-1][name])
        return student.requires_grad_(True).train()

    @torch.no_grad()
    def mean_logits(self, teachers, inputs, classes):
        result = 0
        for model in teachers:
            logits = _check_logits(model(inputs.clone()), len(inputs), classes)
            result = result + logits * (1.0 / len(teachers))
        return _check_logits(result, len(inputs), classes)

    def distil(self, students, teachers, batches, classes, config):
        for model in teachers:
            model.to(self.device).requires_grad_(False).eval()
        optimisers = {k: torch.optim.Adam(m.parameters(), lr=config.learning_rate)
                      for k, m in students.items()}
        schedulers = {k: torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(batches))
                      for k, opt in optimisers.items()} if config.cosine else {}
        temperature = config.temperature
        for batch in batches:
            if (not isinstance(batch, torch.Tensor) or batch.ndim < 1 or batch.numel() == 0
                    or not torch.isfinite(batch).all()):
                raise ValueError("expected a non-empty finite reference tensor")
            inputs = batch.detach().to(self.device)
            logits = self.mean_logits(teachers, inputs, classes)
            target = F.softmax(logits / temperature, dim=1)
            for key, student in students.items():
                opt = optimisers[key]
                opt.zero_grad(set_to_none=True)
                scores = _check_logits(student(inputs.clone()), len(inputs), classes)
                loss = F.kl_div(F.log_softmax(scores / temperature, dim=1),
                                target, reduction="batchmean")
                if not torch.isfinite(loss):
                    raise ValueError("non-finite distillation loss")
                loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), 5., error_if_nonfinite=True)
                opt.step()
                if config.cosine:
                    schedulers[key].step()
        for student in students.values():
            student.zero_grad(set_to_none=True)
            student.eval()
