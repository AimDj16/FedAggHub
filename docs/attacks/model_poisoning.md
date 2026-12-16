# Scaling and sign flipping

These client-side transformations assume control of the submitted mapping.
The implemented operations act on supplied NumPy arrays. They ignore
`global_update`. The FedAvg contract expects full states, not deltas.
The scaling unit test verifies multiplication only. It does not demonstrate
replacement of a global model or any particular classification outcome.

All supplied fields enter arithmetic, including buffers. Conversion through
float64 can lose integer precision. A scalar can retain its shape but lose
non-native byte order. Verify schema and ownership before interpreting results.

See [validation scope](README.md).

## Literature

Bagdasaryan, Veit, Hua, Estrin, Shmatikov. "How to Backdoor Federated
Learning." AISTATS 2020.
