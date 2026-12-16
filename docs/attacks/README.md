# Poisoning Attacks for FedAggHub

This optional package requires NumPy. Install with `python -m pip install ".[numpy]"`.
The aggregation core remains dependency-free.

## Validation scope

The combined tests cover a single NumPy FedAvg round with two clients.
They do not train a model, measure effectiveness or establish compatibility
with all aggregation strategies. The model hooks accept NumPy array mappings,
not Torch modules. The data hooks do not guarantee tensor preservation.
FedAvg expects full states. Scalar multiplication alone does not establish
model replacement.

| Family | Attack | Hook | Registry name |
|---|---|---|---|
| Data poisoning | Label flipping (targeted) | `poison_data` | `label_flipping_targeted` |
| Data poisoning | Label flipping (untargeted) | `poison_data` | `label_flipping_untargeted` |
| Data poisoning | Backdoor (BadNets-style, tabular) | `poison_data` | `backdoor` |
| Model poisoning | Scaling | `poison_update` | `scaling` |
| Model poisoning | Sign flipping | `poison_update` | `sign_flipping` |
| Model poisoning | Gaussian noise | `poison_update` | `gaussian` |

## Audit limitations

The data hooks use offsets within each call, ignoring sample IDs. Changing
batch boundaries or ordering can change the selected observations. Positive
fractions select at least one eligible row when available. Position hashes
do not certify observation identity. Record allocation and ordering separately.
Gaussian calls repeat for a fixed seed, client, dataset and field order.
Descriptions summarise the latest plan and are not complete replay records.

## Check a wheel installation

From the project root, in the environment containing the installed wheel

```sh
python -I -c "import fedagghub, attacks; print(fedagghub.__file__, attacks.__file__)"
python -I -m unittest discover -s tests -v
```
