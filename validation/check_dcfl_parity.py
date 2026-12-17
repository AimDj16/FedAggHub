"""Optional CPU check against a trusted EAD-DC-FL models_and_kd.py."""
import argparse
from pathlib import Path
import runpy

import numpy as np
import torch
from torch import nn
import tensorflow as tf

from fedagghub.backends.dcfl_torch import TorchS4, kd_loss, adam_step


def main(path):
    legacy = runpy.run_path(str(path))
    print("TensorFlow", tf.__version__, "Keras", tf.keras.__version__, "Torch", torch.__version__)
    rng = np.random.default_rng(211)
    x = rng.normal(size=(259, 4)).astype("f4")
    inputs = torch.from_numpy(x)
    backend = TorchS4(inputs, inputs, torch.zeros(len(x), dtype=torch.long))

    def pair():
        w = rng.normal(size=(4, 3)).astype("f4")
        b = rng.normal(size=3).astype("f4")
        model = tf.keras.Sequential([tf.keras.Input(shape=(4,)), tf.keras.layers.Dense(3)])
        model.set_weights([w, b])
        linear = nn.Linear(4, 3)
        linear.load_state_dict(dict(weight=torch.from_numpy(w.T), bias=torch.from_numpy(b)))
        return model, linear

    def compare(label, a, b, tolerance):
        x1, x2 = np.asarray(a), np.asarray(b)
        print(label, "max_abs", np.max(np.abs(x1-x2)))
        if not np.isfinite(x1).all() or not np.isfinite(x2).all():
            raise ValueError("nonfinite result")
        np.testing.assert_allclose(x1, x2, rtol=0, atol=tolerance)

    teacher, t = pair()
    student, s = pair()
    compare("teacher", teacher(x), t(inputs).detach(), 1e-6)
    compare("student", student(x), s(inputs).detach(), 1e-6)
    original = student.get_weights()
    with tf.GradientTape() as tape:
        ref = legacy["kd_loss"](teacher(x), student(x))
    grads = tape.gradient(ref, student.trainable_variables)
    loss = kd_loss(t(inputs), s(inputs))
    compare("loss", ref, loss.detach(), 2e-6)
    loss.backward()
    compare("gradient", grads[0], s.weight.grad.T, 2e-6)
    tf.keras.optimizers.Adam(learning_rate=.001).apply_gradients(
        zip(grads, student.trainable_variables))
    adam_step(s.parameters(), [(torch.zeros_like(p), torch.zeros_like(p))
                               for p in s.parameters()], 1)
    compare("first step", student.get_weights()[0], s.weight.detach().T, 2e-6)
    compare("first bias", student.get_weights()[1], s.bias.detach(), 2e-6)
    student.set_weights(original)
    s.load_state_dict(dict(weight=torch.from_numpy(original[0].T), bias=torch.from_numpy(original[1])))
    ref_losses = legacy["distil"](student, teacher, x, seed=1042)
    _, steps, losses, _ = backend.train_candidate(s, t, 3, 1042)
    if steps != 6:
        raise ValueError("missing tail")
    compare("epoch losses", ref_losses, losses, 1e-5)
    compare("final weights", student.get_weights()[0], s.weight.detach().T, 1e-5)
    compare("final bias", student.get_weights()[1], s.bias.detach(), 1e-5)
    print("PASS synthetic linear CPU fixture")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy_helper", type=Path)
    main(parser.parse_args().legacy_helper)
