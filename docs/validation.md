# Prediction validation

The numerical test in [test_tensor_sheet.py](../tests/test_tensor_sheet.py) compares the executable sheet with a separate llama.cpp evaluation. During spreadsheet prediction it patches `llama_decode` to raise an error. It also checks that later tokens do not affect earlier states, a formula edit changes logits and dependency execution, and generation preserves the exact token-ID prefix.

## Run

Download the demo with `scripts/download_demo.py`, then on Apple silicon:

```sh
GPUAXLE_TEST_SHEET_MODEL=.local/models/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  .venv/bin/python -m unittest discover -s tests -p test_tensor_sheet.py
```

Set `GPUAXLE_TEST_CPU=1` for NumPy/CPU comparison. On Windows, set environment variables in PowerShell and use `.venv\Scripts\python.exe`. The GPU comparison requires a GPU-enabled llama.cpp reference; the explicit CPU test uses wider tolerances for its quantized arithmetic. Set `GPUAXLE_VALIDATION_REPORT=.local/validation.json` to save results and the model SHA-256.

## Recorded results

SmolLM2 135M Instruct Q4_K_M, MLX 0.29.4 / Metal versus llama-cpp-python 0.3.38, Apple M4 Pro with 64 GB memory. The sheet executes 846 tensor cells.

| Prompt                   | Sheet / reference top token | Logit RMSE | Probability total variation |
| ------------------------ | --------------------------- | ---------- | --------------------------- |
| The capital of France is | ` Paris`                    | 0.00381    | 0.00078                     |
| One plus one equals      | space                       | 0.00187    | 0.00034                     |
| Once upon a time         | `,`                         | 0.00359    | 0.00017                     |

A separate Llama 3 8B Instruct Q4_0 run executed 902 cells and selected ` Paris` (ID 12366) for the first prompt. Logit RMSE was 0.0008773 and probability total variation 0.0001913. Top-token probabilities were 0.63659 and 0.63642. Expanded float16 matrices required roughly 16 GB; initial loading and evaluation took about 48 seconds.

These are measured examples, not guarantees for other models or hardware. Native quantized kernels and expanded-weight array operations are not bit-identical. The executor supports standard dense Llama with ordinary RoPE, a 512-token context and full-prefix recomputation. Windows/Linux native hosts and CUDA execution have not been validated on target hardware.

The remaining tests cover scalar formulas/CSV, GGUF tile decoding and bounds, workbook persistence, the desktop bridge, and browser workflows. [BUILDING.md](../BUILDING.md) describes native smoke tests.
