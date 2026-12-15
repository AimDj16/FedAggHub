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

    def reconstruct_fedrolex(self, source, updates, labels, classifier, prior):
        """Mirror ResnetServerRoll.combine with weighting=avg and float32 counters."""
        keys = {k for k, v in source.items() if v.ndim == 1 or k in classifier}
        if prior is None:
            prior = {k: np.ones(source[k].shape, dtype=np.float32) for k in keys}
        if set(prior) != keys:
            raise ValueError("invalid reference counter fields")
        for k, v in prior.items():
            if (v.shape != source[k].shape or v.dtype != np.float32
                    or not np.isfinite(v).all() or (v < 1).any() or (v != np.floor(v)).any()):
                raise ValueError("invalid reference counter")
        counters = self.clone(prior)
        result = self._combine(source, updates, labels, classifier, counters)
        return (*result, counters)

    def _combine(self, source, updates, labels, classifier, counters=None):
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
            if counters is not None:
                # The reference aliases its counter copy after the first convolution.
                # Later vectors and classifier rows see earlier clients' increments.
                acc = np.zeros(value.shape, dtype=np.float32)
                denom = np.zeros_like(acc)
                with np.errstate(over="raise", invalid="raise"):
                    for index, local, _ in selections:
                        if key in counters:
                            weight = counters[key][index]
                            counters[key][index] += 1
                        else:
                            weight = 1
                        acc[index] += weight * local
                        denom[index] += weight
                    np.divide(acc, denom, out=output[key], where=denom > 0)
                continue
            acc = np.zeros(value.shape, dtype=np.float64)
            with np.errstate(over="raise", invalid="raise"):
                for index, local, n in selections:
                    weight = (n / totals[key][index] if labels is None
                              else 1.0 / counts[key][index])
                    acc[index] += local.astype(np.float64, copy=False) * weight
                np.copyto(output[key], acc, where=counts[key] > 0, casting="same_kind")
        return output, counts, totals

    def nested_extract(self, shared, specific, shapes):
        out = self.clone(specific)
        for key, shape in shapes.items():
            out[key] = np.array(shared[key][tuple(map(slice, shape))], copy=True)
        return out

    def nested_average(self, shared, specific, groups, clear_shapes):
        counts = {}
        for key, source in shared.items():
            count = counts[key] = np.zeros(source.shape, dtype=np.int64)
            acc = np.zeros(source.shape, dtype=np.float64)
            if key in clear_shapes:
                source[tuple(map(slice, clear_shapes[key]))] = 0
            for batch in groups.values():
                for state in batch:
                    if key in state:
                        region = tuple(map(slice, state[key].shape))
                        count[region] += 1
                        acc[region] += state[key]
            np.divide(acc, count, out=source, where=count > 0)

        for group, fields in specific.items():
            batch = groups[group]
            if not batch:
                continue
            for key, source in fields.items():
                if key.split(".")[-1] == "num_batches_tracked":
                    if source.shape or source.dtype.kind not in "iu":
                        raise ValueError("batch counters must be integer scalars")
                    values = [int(source)] + [int(state[key]) for state in batch]
                    if min(values) < 0 or sum(values) > np.iinfo(source.dtype).max:
                        raise ValueError("negative or overflowing batch counter")
                    source[...] = sum(values)
                elif source.dtype.kind == "f":
                    acc = np.zeros(source.shape, dtype=np.float64)
                    for state in batch:
                        acc += state[key] / np.float64(len(batch))
                    source[...] = acc
                else:
                    raise ValueError("only batch counters may be non-floating")
        return shared, specific, counts
