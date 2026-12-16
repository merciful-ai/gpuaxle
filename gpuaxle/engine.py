"""Pinned llama.cpp C API, with bounded copies of real evaluation tensors.

The tensor prefix follows ggml.h in llama-cpp-python 0.3.38. Never dereference
GPU data pointers; ggml_backend_tensor_get performs the device transfer.
"""
import ctypes as C
from pathlib import Path
import re
import sys
import time
import numpy as np
import llama_cpp.llama_cpp as L


class TensorPrefix(C.Structure):
    _fields_ = [('type', C.c_int), ('buffer', C.c_void_p),
                ('ne', C.c_int64*4), ('nb', C.c_size_t*4)]


class Engine:
    def __init__(self, path, gpu_layers=-1, context=512):
        self.model = self.ctx = None
        self.snapshots = {}
        self.trace_layer = None
        self.capture_bytes = 0
        self.trace_errors = []
        self.gpu_layers = gpu_layers
        self.context = context
        library = {'darwin': 'libggml-base.dylib', 'win32': 'ggml-base.dll'}.get(sys.platform, 'libggml-base.so')
        directory = Path(L.__file__).parent/'lib'
        candidates = [directory/library, directory/('lib'+library)]
        library_path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if library_path is None:
            raise OSError(f'Cannot find {library} in the pinned llama-cpp-python runtime: {directory}')
        self.ggml = C.CDLL(str(library_path))
        self.ggml.ggml_get_name.argtypes = [C.c_void_p]
        self.ggml.ggml_get_name.restype = C.c_char_p
        self.ggml.ggml_is_contiguous.argtypes = [C.c_void_p]
        self.ggml.ggml_is_contiguous.restype = C.c_bool
        self.ggml.ggml_backend_tensor_get.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_size_t]
        self.ggml.ggml_backend_tensor_get.restype = None
        self.callback = L.ggml_backend_sched_eval_callback(self._capture)
        L.llama_backend_init()
        params = L.llama_model_default_params()
        params.n_gpu_layers = gpu_layers
        if gpu_layers == 0:
            # An explicit empty device list prevents creating a Metal backend
            # even when no layers or KV tensors would be offloaded.
            self._cpu_devices = (C.c_void_p * 1)(None)
            params.devices = C.addressof(self._cpu_devices)
        self.model = L.llama_model_load_from_file(str(path).encode(), params)
        if not self.model:
            raise ValueError('llama.cpp could not load this model architecture or quantization.')
        params = L.llama_context_default_params()
        params.n_ctx = params.n_batch = params.n_ubatch = context
        params.n_threads = params.n_threads_batch = 4
        params.cb_eval = self.callback
        if gpu_layers == 0:
            params.offload_kqv = False
            params.op_offload = False
        # Unfused attention is easier to inspect. GPU matrix operations still run.
        params.flash_attn_type = L.LLAMA_FLASH_ATTN_TYPE_DISABLED
        self.ctx = L.llama_init_from_model(self.model, params)
        if not self.ctx:
            self.close()
            raise ValueError('Could not create inference context. Metal requires GPU access; use --cpu if unavailable.')
        self.vocab = L.llama_model_get_vocab(self.model)

    def close(self):
        if self.ctx:
            L.llama_free(self.ctx)
            self.ctx = None
        if self.model:
            L.llama_model_free(self.model)
            self.model = None

    def _capture(self, pointer, ask, _):
        # Exceptions must not escape a C callback.
        try:
            name = self.ggml.ggml_get_name(pointer).decode(errors='replace')
            selected = self.trace_layer is not None and (
                name in ('inp_embd', 'embd', 'result_norm') or
                bool(re.search(rf'-{self.trace_layer}$', name)) and not name.startswith(('cache_', 'view_')))
            tensor = C.cast(pointer, C.POINTER(TensorPrefix)).contents
            count = int(np.prod(list(tensor.ne)))
            if ask:
                return bool(selected and tensor.type == 0 and
                            count*4 <= 4*1024*1024 and
                            self.capture_bytes+count*4 <= 16*1024*1024 and
                            self.ggml.ggml_is_contiguous(pointer))
            if not selected:
                return True
            data = np.empty(count, dtype=np.float32)
            self.ggml.ggml_backend_tensor_get(pointer, data.ctypes.data, 0, data.nbytes)
            shape = list(reversed([int(n) for n in tensor.ne]))
            while len(shape) > 2 and shape[0] == 1:
                shape.pop(0)
            matrix = data.reshape(-1, int(tensor.ne[0]))
            self.snapshots[name] = {'shape': shape, 'data': matrix}
            self.capture_bytes += data.nbytes
            return True
        except Exception as error:
            self.trace_errors.append(str(error))
            return False if ask else True

    def piece(self, token):
        buf = C.create_string_buffer(256)
        n = L.llama_token_to_piece(self.vocab, token, buf, len(buf), 0, True)
        if n < 0:
            buf = C.create_string_buffer(-n)
            n = L.llama_token_to_piece(self.vocab, token, buf, len(buf), 0, True)
        return buf.raw[:max(n, 0)].decode('utf-8', errors='replace')

    def predict(self, prompt, layer=0, top_k=12, token_ids=None):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('Enter a nonempty prompt.')
        if len(prompt.encode()) > 32768:
            raise ValueError('The POC accepts prompts up to 32 KiB.')
        text = prompt.encode()
        tokens = (L.llama_token*self.context)()
        if token_ids is None:
            n = L.llama_tokenize(self.vocab, text, len(text), tokens, self.context, True, False)
        else:
            if not isinstance(token_ids,list) or not 1<=len(token_ids)<=self.context or any(type(t) is not int or not 0<=t<L.llama_vocab_n_tokens(self.vocab) for t in token_ids):
                raise ValueError('Invalid token-cell chain.')
            n=len(token_ids)
            tokens[:n]=token_ids
        if n < 0 or n > self.context:
            raise ValueError(f'Prompt exceeds the {self.context}-token POC context limit.')
        self.trace_layer = layer
        self.snapshots, self.trace_errors, self.capture_bytes = {}, [], 0
        L.llama_memory_clear(L.llama_get_memory(self.ctx), True)
        started = time.perf_counter()
        batch = L.llama_batch_get_one(tokens, n)
        if L.llama_decode(self.ctx, batch) != 0:
            raise ValueError('Model evaluation failed.')
        logits_ptr = L.llama_get_logits_ith(self.ctx, -1)
        if not logits_ptr:
            raise ValueError('Model did not produce logits.')
        logits = np.ctypeslib.as_array(logits_ptr, shape=(L.llama_vocab_n_tokens(self.vocab),)).astype(np.float64)
        self.last_logits = logits.copy()
        if not np.isfinite(logits).all():
            raise ValueError('Model produced non-finite logits.')
        # Probabilities over the ENTIRE vocabulary, before selecting top-k.
        weights = np.exp(logits-logits.max())
        probabilities = weights / weights.sum()
        best = np.argsort(logits)[-top_k:][::-1]
        return {
            'tokens': [{'id': int(t), 'text': self.piece(t)} for t in tokens[:n]],
            'candidates': [{'id': int(i), 'text': self.piece(int(i)),
                            'logit': float(logits[i]), 'probability': float(probabilities[i])} for i in best],
            'elapsed_ms': round((time.perf_counter()-started)*1000, 1),
            'vocabulary': len(logits), 'trace_bytes': self.capture_bytes,
            'trace_errors': self.trace_errors,
            'activations': [{'name': k, 'shape': v['shape'],
                             'rows': v['data'].shape[0], 'cols': v['data'].shape[1],
                             'type': 'F32', 'bytes': v['data'].nbytes} for k, v in self.snapshots.items()],
            'backend': 'GPU requested (Metal on macOS)' if self.gpu_layers else 'CPU',
            'source': 'llama.cpp reference',
        }

    def tile(self, name, row, col, rows, cols):
        if name not in self.snapshots:
            raise ValueError('Activation is unavailable; run a prediction with tracing enabled.')
        matrix = self.snapshots[name]['data']
        if not 0 <= row < matrix.shape[0] or not 0 <= col < matrix.shape[1]:
            raise ValueError('Coordinates outside the activation.')
        if not 1 <= rows <= 64 or not 1 <= cols <= 64:
            raise ValueError('Invalid tile size.')
        view = matrix[row:row+rows, col:col+cols]
        return {'row': row, 'col': col, 'rows': view.shape[0], 'cols': view.shape[1],
                'values': view.tolist(), 'source_bytes': view.nbytes}
