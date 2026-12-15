"""Dense NumPy model states with explicit server-owned buffers."""

import numpy as np

from ..core import FieldSpec


class NumPyBackend:
    def __init__(self, *, buffers=()):
        self.buffers = frozenset(buffers)

    def describe(self, state):
        for name, value in state.items():
            if type(value) is not np.ndarray or value.dtype.kind not in "fiub":
                raise TypeError("expected dense real numeric or boolean arrays")
            role = "buffer" if name in self.buffers else "parameter"
            if value.dtype.kind == "f":
                if value.itemsize > 8 or not np.isfinite(value).all():
                    raise ValueError("expected finite float16/32/64 values")
            elif role != "buffer":
                raise TypeError("non-floating fields must be declared buffers")
            yield FieldSpec(name, value.shape, value.dtype.str, role)

    def clone(self, state):
        return {key: value.copy() for key, value in state.items()}

    def weighted_mean(self, source, updates):
        total = sum(n for _, n in updates)
        output = {}
        for key, value in source.items():
            if key in self.buffers:
                output[key] = value.copy()
                continue
            acc = np.zeros(value.shape, dtype=np.float64)
            with np.errstate(over="raise", invalid="raise"):
                for state, count in updates:
                    acc += state[key].astype(np.float64, copy=False) * (count / total)
                output[key] = acc.astype(value.dtype)
        return output

    def extract(self, state, mapping):
        return {f.name: np.array(state[f.name][np.ix_(*f.axes)], copy=True)
                for f in mapping.fields}

    def reconstruct(self, source, updates):
        return self._combine(source, updates, None, ())

    def reconstruct_heterofl(self, source, updates, labels, classifier):
        """Uniform contributor mean, optionally restricted to trained classes."""
        return self._combine(source, updates, labels, classifier)

    def _combine(self, source, updates, labels, classifier):
        if sum(n for _, _, n in updates) > np.iinfo(np.int64).max:
            raise OverflowError("mapped sample totals exceed int64")
        output = self.clone(source)
        counts, totals = {}, {}
        for key, value in source.items():
            if key in self.buffers:
                continue
            counts[key] = np.zeros(value.shape, dtype=np.int64)
            totals[key] = np.zeros(value.shape, dtype=np.int64)
            selections = []
            for mapping, state, n in updates:
                field = next(f for f in mapping.fields if f.name == key)
                axes = field.axes
                local = state[key]
                if labels is not None and key in classifier:
                    rows = labels[mapping.client_id]
                    axes = (rows, *axes[1:])
                    local = np.take(local, rows, axis=0)
                index = np.ix_(*axes)
                counts[key][index] += 1
                totals[key][index] += n
                selections.append((index, local, n))
            acc = np.zeros(value.shape, dtype=np.float64)
            with np.errstate(over="raise", invalid="raise"):
                for index, local, n in selections:
                    weight = (n / totals[key][index] if labels is None
                              else 1.0 / counts[key][index])
                    acc[index] += local.astype(np.float64, copy=False) * weight
                np.copyto(output[key], acc, where=counts[key] > 0, casting="same_kind")
        return output, counts, totals
