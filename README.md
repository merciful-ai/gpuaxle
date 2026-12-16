# gpuaxle

A desktop spreadsheet for browsing GGUF weights and computing next-token predictions with executable tensor formulas.

[Background: A Calculator for Words](https://merciful.ai/blog/gpuaxle/)

![Prompt sheet with token rows and a calculated next token](docs/prompt.png)

## Run from source

On Apple silicon, install Python 3.10+ and Node 22.18+, then:

```sh
bash scripts/setup.sh
.venv/bin/python scripts/download_demo.py
npm run build
.venv/bin/python -m gpuaxle.server \
  --model .local/models/SmolLM2-135M-Instruct-Q4_K_M.gguf
```

Open http://127.0.0.1:8765. The download script verifies a pinned Apache-2.0 SmolLM2 135M GGUF (105 MB).

To build the macOS application, install Xcode Command Line Tools and run:

```sh
.venv/bin/python -m pip install -r requirements-build.txt
npm run build:mac
open release/gpuaxle.app
```

The app bundles its runtime and demo model. **Open Model…** selects another local GGUF; **Local models…** also finds existing Ollama files without using an Ollama service.

| Platform                 | Desktop host       | Spreadsheet executor    | Status       |
| ------------------------ | ------------------ | ----------------------- | ------------ |
| Apple silicon, macOS 15+ | AppKit / WKWebView | MLX / Metal             | Tested       |
| Windows 11 x64           | WebView2           | CuPy / NVIDIA CUDA 12.x | Experimental |
| Linux x64                | GTK / WebKit       | CuPy / NVIDIA CUDA 12.x | Experimental |

[BUILDING.md](BUILDING.md) covers Windows/Linux setup, packaging, and native smoke tests. Those ports need validation on target hardware. `--cpu` explicitly selects the NumPy fallback; missing CUDA does not silently select it.

## Workbook

| Sheet     | Contents                                                                                         |
| --------- | ------------------------------------------------------------------------------------------------ |
| Worksheet | Editable cells, arithmetic, ranges, SUM/AVERAGE/MIN/MAX, CSV import/export, TSV paste, undo/redo |
| Prompt    | Input text, editable token IDs, generated token rows, next-token probabilities                   |
| Weights   | Read-only tensor values decoded from the GGUF file                                               |
| Compute   | Executable tensor formulas with output shapes, sample values and timings                         |
| Trace     | Retained intermediate arrays from the selected layer                                             |

**Calculate** predicts one token. **Append token** adds its ID to the prompt; **Generate** repeats for up to 32 tokens. Generation preserves token IDs between steps and stops at an end token or the context limit.

The Compute sheet evaluates formulas such as:

```text
B1 = TOKENS("Prompt!C9:C13")
B2 = GATHER(WEIGHT("token_embd.weight"),B1)
B3 = RMSNORM(B2,WEIGHT("blk.0.attn_norm.weight"),0.00001)
B4 = MATMUL(B3,TRANSPOSE(WEIGHT("blk.0.attn_q.weight")))
```

Cells can hold entire arrays. The formula graph runs through the model's attention and feed-forward layers to vocabulary scores. Editing a Compute formula changes the forward pass; **Reset formulas** restores the default graph.

![Compute sheet with an executable embedding lookup selected](docs/compute.png)

llama.cpp supplies tokenization and the separately selected reference engine. Spreadsheet mode evaluates the formula graph using array primitives. The scalar Worksheet also supports references such as `=Prompt!B2`, `=NEXT(B2)`, `=WEIGHT("name",row,col)` and `=ACTIVATION("name",row,col)`; tensor coordinates are zero-based.

## Supported models and limits

- Standard dense Llama architecture with ordinary RoPE. MoE, biased projections, scaled RoPE, split GGUF and safetensors are not implemented.
- A 512-token context; the full prefix is recomputed for each prediction, without an incremental KV cache.
- Browsing uses read-only memory mapping and tiles up to 64 × 64 values. Calculation expands weights into memory; the tested Llama 3 8B Q4_0 checkpoint requires roughly 16 GB for matrices.
- Models below one billion stored parameters use float32 weights. Larger models use float16 matrix storage and float32 activations. Scores can differ from quantized native inference.
- One workbook and calculation at a time. Weights are read-only; there is no training or XLSX support. CSV export contains evaluated Worksheet values.

## Development and tests

```sh
npm test
.venv/bin/python -m unittest discover -s tests
npm run build
# With the source server running:
npm run test:ui
```

`npm run dev` runs Vite with API requests proxied to the Python server. Native workbooks persist in the platform's application-data directory; browser workbooks use local storage.

[Validation](docs/validation.md) includes real-model tests that disable `llama_decode` during spreadsheet prediction and check formula edits, causality and token chains.

## License

Application code is [MIT](LICENSE). Dependencies and model weights retain their own licenses; see [third-party notices](THIRD_PARTY_NOTICES.md). Native packaging preserves dependency notices and required source. Weights and generated builds are excluded from Git.

Inspired by Ishan Anand's [Spreadsheets Are All You Need](https://spreadsheets-are-all-you-need.ai/), which implements GPT-2 in Excel.
