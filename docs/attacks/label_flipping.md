# Label corruption

The client is assumed to control local training labels. Both registered modes
restrict eligibility to one source class. The untargeted mode uses a fixed
class shift and is not equivalent to random all-class corruption.

The selection is local to a call. The tests do not establish stable identity
across permutations or different batches, or demonstrate downstream model effects.

See [audit limitations](README.md).

## Literature

Label flipping is the canonical data-poisoning baseline in federated learning
surveys (e.g. Tolpegin et al. 2020 on targeted label flipping in FL).
