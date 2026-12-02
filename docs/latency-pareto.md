# Darcy32 latency and error benchmark

Compare all 15 width-study configurations with three compact references chosen before training. The original structured-grid Transolver uses four untied blocks, width 16, four heads and 32 slices. The FNO uses four Fourier layers, width 8 and six retained modes per band and direction. The two-level U-Net uses base width 8, double convolutions, max pooling, skip concatenations and transposed-convolution upsampling. The FNO and U-Net are local implementations of the published architectures. Three training seeds (20–22), train and validation splits, 40 epochs, optimizer, objective, and checkpoint selection follow the completed width study. Held-out indices 200–399 support a descriptive comparison. Parameter totals and training FLOPs differ across families.

Time every selected checkpoint again on the same MPS device with batch size one and a resident 32×32 input. Shuffle model order each of three rounds, warm up each model and synchronize each measurement. Use the median of per-round, per-seed median latencies. Error is mean per-case relative L2 across three seeds. For stochastic models, average the error of individual forwards. A point is dominated when another measured configuration is at least as good on both axes and strictly better on one. Frontier membership uses point estimates. The benchmark covers one resolution, device and training budget.

Run the control and reference smoke with `uv run --locked python -m looped_transolver.reference_benchmark smoke`. Run the training, test evaluation and timing with the same command ending in `run`.

Original Transolver sources are pinned to thuml/Transolver revision 75e0f67643806a81cd1d3f6adc88dd8c02416fe7. Local adaptations use relative imports and PyTorch's truncated-normal initializer. [Transolver upstream](https://github.com/thuml/Transolver/tree/75e0f67643806a81cd1d3f6adc88dd8c02416fe7/PDE-Solving-StandardBenchmark/model). [FNO paper](https://arxiv.org/abs/2010.08895). [U-Net paper](https://arxiv.org/abs/1505.04597).

After the benchmark finishes, regenerate the results and figures with the following commands.

```sh
uv run --locked python scripts/check_pareto.py
uv run --no-project --python 3.12 --with matplotlib==3.11.2 --with adjustText --with plotly python scripts/plot_latency_pareto.py
```
