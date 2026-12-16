"""Executable tensor-cell workbook for standard dense Llama GGUF models.

Prediction is evaluated from these cell formulas, not llama_decode. MLX supplies
Metal primitives on Apple silicon; NumPy supplies portable CPU primitives.
"""
import ast
from collections import Counter
from dataclasses import dataclass
import math
import re
import time
import numpy as np
from gguf.quants import dequantize
from .array_backend import array_backend, backend_name, to_numpy


MAX_WEIGHT_BYTES = 36 * 1024**3
FUNCTIONS = {'TOKENS', 'WEIGHT', 'GATHER', 'TRANSPOSE', 'MATMUL', 'RMSNORM',
             'HEADS', 'ROPE', 'REPEAT_KV', 'PERMUTE', 'SCALE', 'CAUSAL_MASK',
             'SOFTMAX', 'MERGE_HEADS', 'ADD', 'SILU', 'MULTIPLY', 'LAST', 'IDENTITY'}


@dataclass
class Cell:
    ref: str
    name: str
    formula: str
    layer: int | None = None


def support(model):
    fields = model.metadata()['fields']
    reason = None
    if fields.get('general.architecture') != 'llama':
        reason = 'The spreadsheet executor currently supports standard dense Llama architecture only.'
    elif fields.get('llama.expert_count', 0):
        reason = 'Mixture-of-experts formulas have not been implemented.'
    elif fields.get('llama.rope.scaling.type', 'none') not in ('none', ''):
        reason = 'Scaled RoPE variants are not implemented in the spreadsheet executor.'
    elif any('rope_freqs' in name or 'rope_factors' in name for name in model.tensors):
        reason = 'This checkpoint needs architecture-specific RoPE frequency factors.'
    elif any(name.endswith('.bias') for name in model.tensors):
        reason = 'Biased projections are not implemented in the first spreadsheet executor.'
    parameters=sum(int(t.n_elements) for t in model.tensors.values())
    half_matrices=parameters>=1_000_000_000
    size = sum(int(t.n_elements)*(2 if half_matrices and len(t.shape)>1 else 4) for t in model.tensors.values())
    if size > MAX_WEIGHT_BYTES:
        reason = 'Expanded spreadsheet weights exceed the 36 GiB safety budget. Use a smaller model or the reference engine.'
    return {'supported': reason is None, 'reason': reason, 'weight_bytes': size,
            'precision': 'float16 matrix storage / float32 activations' if half_matrices else 'float32', 'context': 512,
            'half_matrices':half_matrices}


def plan(model, token_count):
    info = support(model)
    if not info['supported']:
        raise ValueError(info['reason'])
    fields = model.metadata()['fields']
    heads = int(fields['llama.attention.head_count'])
    kv_heads = int(fields.get('llama.attention.head_count_kv', heads))
    width = int(fields['llama.embedding_length'])
    head_dim = width // heads
    rope_dim = int(fields.get('llama.rope.dimension_count', head_dim))
    theta = float(fields.get('llama.rope.freq_base', 10000))
    epsilon = float(fields.get('llama.attention.layer_norm_rms_epsilon', 1e-5))
    cells = []
    def add(name, formula, layer=None):
        ref = f'B{len(cells)+1}'
        cells.append(Cell(ref, name, formula, layer))
        return ref
    ids = add('Input token cells', f'=TOKENS("Prompt!C9:C{8+token_count}")')
    hidden = add('Token embedding lookup', f'=GATHER(WEIGHT("token_embd.weight"),{ids})')
    embedding_ref = hidden
    for layer in range(int(fields['llama.block_count'])):
        prefix = f'blk.{layer}'
        def op(name, formula):
            return add(f'Layer {layer} · {name}', formula, layer)
        norm = op('attention RMS norm', f'=RMSNORM({hidden},WEIGHT("{prefix}.attn_norm.weight"),{epsilon})')
        q = op('query projection', f'=MATMUL({norm},TRANSPOSE(WEIGHT("{prefix}.attn_q.weight")))')
        k = op('key projection', f'=MATMUL({norm},TRANSPOSE(WEIGHT("{prefix}.attn_k.weight")))')
        v = op('value projection', f'=MATMUL({norm},TRANSPOSE(WEIGHT("{prefix}.attn_v.weight")))')
        q = op('query heads', f'=HEADS({q},{heads})')
        k = op('key heads', f'=HEADS({k},{kv_heads})')
        v = op('value heads', f'=HEADS({v},{kv_heads})')
        q = op('query rotary positions', f'=ROPE({q},{theta},{rope_dim})')
        k = op('key rotary positions', f'=ROPE({k},{theta},{rope_dim})')
        k = op('repeat grouped keys', f'=REPEAT_KV({k},{heads//kv_heads})')
        v = op('repeat grouped values', f'=REPEAT_KV({v},{heads//kv_heads})')
        q = op('query axes', f'=PERMUTE({q},1,0,2)')
        k = op('key axes', f'=PERMUTE({k},1,2,0)')
        v = op('value axes', f'=PERMUTE({v},1,0,2)')
        scores = op('scaled query-key dot products', f'=SCALE(MATMUL({q},{k}),{1/math.sqrt(head_dim)})')
        masked = op('causal attention mask', f'=CAUSAL_MASK({scores})')
        attention = op('attention probabilities', f'=SOFTMAX({masked})')
        context = op('weighted value sum', f'=MATMUL({attention},{v})')
        context = op('merge attention heads', f'=MERGE_HEADS({context})')
        projected = op('attention output projection', f'=MATMUL({context},TRANSPOSE(WEIGHT("{prefix}.attn_output.weight")))')
        residual = op('attention residual addition', f'=ADD({hidden},{projected})')
        norm = op('feed-forward RMS norm', f'=RMSNORM({residual},WEIGHT("{prefix}.ffn_norm.weight"),{epsilon})')
        gate = op('feed-forward gate projection', f'=MATMUL({norm},TRANSPOSE(WEIGHT("{prefix}.ffn_gate.weight")))')
        up = op('feed-forward up projection', f'=MATMUL({norm},TRANSPOSE(WEIGHT("{prefix}.ffn_up.weight")))')
        activation = op('SiLU gate activation', f'=SILU({gate})')
        product = op('gated feature product', f'=MULTIPLY({activation},{up})')
        down = op('feed-forward down projection', f'=MATMUL({product},TRANSPOSE(WEIGHT("{prefix}.ffn_down.weight")))')
        hidden = op('feed-forward residual addition', f'=ADD({residual},{down})')
    normalized = add('Final RMS norm', f'=RMSNORM({hidden},WEIGHT("output_norm.weight"),{epsilon})')
    last = add('Final token position', f'=LAST({normalized})')
    output_weight = 'output.weight' if 'output.weight' in model.tensors else 'token_embd.weight'
    logits = add('Vocabulary projection / logits', f'=MATMUL({last},TRANSPOSE(WEIGHT("{output_weight}")))')
    probabilities = add('Full-vocabulary probabilities', f'=SOFTMAX({logits})')
    return cells, {'embedding_ref': embedding_ref, 'norm_ref': normalized,
                   'logits_ref': logits, 'probabilities_ref': probabilities}


class Formula:
    def __init__(self, text):
        if not isinstance(text, str) or not text.startswith('=') or len(text) > 2048:
            raise ValueError('Tensor formulas start with = and are limited to 2,048 characters.')
        try:
            self.root = ast.parse(text[1:], mode='eval').body
        except (SyntaxError, RecursionError) as error:
            raise ValueError('Invalid tensor formula.') from error
        self.dependencies = set()
        self.weights = set()
        def validate(node, depth=0):
            if depth > 32:
                raise ValueError('Tensor formula nesting is too deep.')
            if isinstance(node, ast.Constant) and type(node.value) in (str, int, float):
                if type(node.value) is float and not math.isfinite(node.value):
                    raise ValueError('Tensor formula constants must be finite.')
                return
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                validate(node.operand, depth+1)
                return
            if isinstance(node, ast.Name) and re.fullmatch(r'B[1-9][0-9]*', node.id):
                self.dependencies.add(node.id)
                return
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and not node.keywords:
                if node.func.id == 'WEIGHT':
                    if len(node.args) != 1 or not isinstance(node.args[0], ast.Constant) or not isinstance(node.args[0].value, str):
                        raise ValueError('WEIGHT requires a literal tensor name.')
                    self.weights.add(node.args[0].value)
                for arg in node.args:
                    validate(arg, depth+1)
                return
            raise ValueError('Only tensor functions, constants, and B-cell references are allowed.')
        validate(self.root)

    def evaluate(self, values, functions):
        def visit(node):
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.Name):
                return values[node.id]
            if isinstance(node, ast.UnaryOp):
                return -visit(node.operand)
            return functions[node.func.id](*[visit(arg) for arg in node.args])
        return visit(self.root)


def compile_plan(cells, output_ref, overrides):
    if not isinstance(overrides, dict) or len(overrides) > 128:
        raise ValueError('At most 128 computation cells may be overridden.')
    known = {cell.ref: cell for cell in cells}
    if any(key not in known or key == 'B1' for key in overrides):
        raise ValueError('Unknown or protected computation cell.')
    parsed = {cell.ref: Formula(overrides.get(cell.ref, cell.formula)) for cell in cells}
    order, done, visiting = [], set(), set()
    def visit(ref):
        if ref in visiting:
            raise ValueError(f'Circular tensor formula reference at {ref}.')
        if ref in done:
            return
        if ref not in known:
            raise ValueError(f'Unknown computation cell {ref}.')
        visiting.add(ref)
        for dependency in sorted(parsed[ref].dependencies, key=lambda x: int(x[1:])):
            visit(dependency)
        visiting.remove(ref)
        done.add(ref)
        order.append(ref)
    try:
        visit(output_ref)
    except RecursionError as error:
        raise ValueError('Tensor dependency graph is too deep.') from error
    return parsed, order


class TensorSheet:
    def __init__(self, model, cpu=False, progress=None):
        self.model = model
        info = support(model)
        if not info['supported']:
            raise ValueError(info['reason'])
        mx = array_backend(cpu)
        self.mx = mx
        if backend_name(cpu) == 'CuPy CUDA':
            free_bytes, _ = mx.module.cuda.runtime.memGetInfo()
            if info['weight_bytes'] > free_bytes * .85:
                raise ValueError('Expanded spreadsheet weights exceed 85% of currently free GPU memory. Choose a smaller model or explicitly use --cpu.')
        self.half_matrices=info['half_matrices']
        self.precision=info['precision']
        self.weights = {}
        self.snapshots = {}
        self.graph = []
        self.progress = progress or (lambda *args: None)
        self.cpu = cpu
        self.last_logits = None
        self.last_probabilities = None

    def close(self):
        self.weights.clear()
        self.snapshots.clear()
        self.mx.clear_cache()

    def weight(self, name):
        if name not in self.weights:
            if name not in self.model.tensors:
                raise ValueError(f'Unknown GGUF tensor {name}.')
            tensor = self.model.tensors[name]
            shape = tuple(int(n) for n in reversed(tensor.shape))
            if len(shape) > 2:
                raise ValueError('The current spreadsheet executor supports dense matrix/vector weights only.')
            parts = []
            if len(shape) == 1:
                value = self.mx.array(dequantize(tensor.data, tensor.tensor_type).astype(np.float32).reshape(shape))
            else:
                rows_per_chunk = max(1, 8*1024*1024//(shape[-1]*4))
                for start in range(0, shape[0], rows_per_chunk):
                    decoded = dequantize(tensor.data[start:start+rows_per_chunk], tensor.tensor_type).astype(np.float32)
                    part = self.mx.array(decoded.reshape(-1, shape[-1]),dtype=self.mx.float16 if self.half_matrices else self.mx.float32)
                    self.mx.eval(part)
                    parts.append(part)
                value = self.mx.concatenate(parts, axis=0) if len(parts)>1 else parts[0]
            self.mx.eval(value)
            self.weights[name] = value
        return self.weights[name]

    def functions(self, ids):
        mx = self.mx
        max_elements=16*1024*1024
        def matmul(a,b):
            if a.ndim<2 or b.ndim<2:
                raise ValueError('MATMUL expects matrices or batches of matrices.')
            batches=np.broadcast_shapes(tuple(a.shape[:-2]),tuple(b.shape[:-2]))
            if math.prod(batches)*a.shape[-2]*b.shape[-1]>max_elements:
                raise ValueError('This matrix product exceeds the 64 MiB output-cell budget.')
            return mx.matmul(a,b).astype(mx.float32)
        def repeat_kv(x,n):
            n=int(n)
            if not 1<=n<=64 or x.size*n>max_elements:
                raise ValueError('Repeated heads exceed the computation-cell budget.')
            return mx.repeat(x,n,axis=1)
        def get_tokens(source):
            if source != f'Prompt!C9:C{8+len(ids)}':
                raise ValueError('TOKENS must reference the complete current Prompt token-ID range.')
            return mx.array(ids, dtype=mx.int32)
        def rms_norm(x, weight, epsilon):
            return x * mx.rsqrt(mx.mean(mx.square(x), axis=-1, keepdims=True)+epsilon) * weight
        def heads(x, count):
            if not 1<=count<=256 or x.shape[-1]%int(count):
                raise ValueError('Invalid attention head count.')
            return x.reshape(x.shape[0], int(count), -1)
        def rope(x, theta, dimensions):
            dimensions = int(dimensions)
            if dimensions % 2 or dimensions > x.shape[-1]:
                raise ValueError('Invalid rotary dimension count.')
            frequencies = mx.power(float(theta), -mx.arange(0, dimensions, 2, dtype=mx.float32)/dimensions)
            angles = mx.arange(x.shape[0], dtype=mx.float32)[:,None,None] * frequencies[None,None,:]
            cosine, sine = mx.cos(angles), mx.sin(angles)
            # GGUF Llama Q/K rows are converted to adjacent-pair rotary layout.
            even, odd = x[...,:dimensions:2], x[...,1:dimensions:2]
            rotated = mx.stack([even*cosine-odd*sine, even*sine+odd*cosine], axis=-1).reshape(*x.shape[:-1], dimensions)
            return mx.concatenate([rotated,x[...,dimensions:]],axis=-1) if dimensions<x.shape[-1] else rotated
        def causal_mask(scores):
            size = scores.shape[-1]
            if size>512:
                raise ValueError('Causal attention is limited to 512 positions.')
            mask = mx.arange(size)[None,:] > mx.arange(size)[:,None]
            return mx.where(mask, mx.array(float('-inf'), dtype=scores.dtype), scores)
        return {'TOKENS': get_tokens, 'WEIGHT': self.weight, 'GATHER': lambda weight,indices: weight[indices].astype(mx.float32),
                'TRANSPOSE': lambda x: mx.swapaxes(x,-1,-2), 'MATMUL': matmul,
                'RMSNORM': rms_norm, 'HEADS': heads, 'ROPE': rope,
                'REPEAT_KV': repeat_kv,
                'PERMUTE': lambda x,*axes: mx.transpose(x,tuple(int(v) for v in axes)),
                'SCALE': lambda x,scale: x*scale, 'CAUSAL_MASK': causal_mask,
                'SOFTMAX': lambda x: mx.softmax(x,axis=-1),
                'MERGE_HEADS': lambda x: mx.transpose(x,(1,0,2)).reshape(x.shape[1],-1),
                'ADD': lambda a,b: a+b, 'SILU': lambda x:x*mx.sigmoid(x),
                'MULTIPLY': lambda a,b:a*b, 'LAST': lambda x:x[-1:], 'IDENTITY': lambda x:x}

    def predict(self, ids, tokenizer, layer=0, overrides=None):
        if not 1 <= len(ids) <= 512:
            raise ValueError('Spreadsheet inference accepts 1–512 token cells.')
        started = time.perf_counter()
        self.mx.set_default_device(self.mx.cpu if self.cpu else self.mx.gpu)
        cells, outputs = plan(self.model, len(ids))
        overrides = overrides or {}
        parsed, order = compile_plan(cells, outputs['probabilities_ref'], overrides)
        if outputs['probabilities_ref'] in overrides:
            raise ValueError('The final SOFTMAX output cell is protected; edit its input computation cells instead.')
        if outputs['logits_ref'] not in order or 'B1' not in order:
            raise ValueError('The final output must depend on the token cells and vocabulary projection.')
        needed = set().union(*(parsed[ref].weights for ref in order))
        total = len(needed)
        for index,name in enumerate(sorted(needed)):
            self.progress('Loading spreadsheet weights',index,total,name)
            self.weight(name)
        self.snapshots = {}
        self.last_logits = self.last_probabilities = None
        retained_bytes = 0
        values, ledger = {}, {}
        counts = Counter(dependency for ref in order for dependency in parsed[ref].dependencies)
        by_ref = {cell.ref:cell for cell in cells}
        functions = self.functions(ids)
        for index,ref in enumerate(order):
            cell = by_ref[ref]
            self.progress('Evaluating computation cells',index,len(order),f'{ref}: {cell.name}')
            tick = time.perf_counter()
            try:
                value = parsed[ref].evaluate(values,functions)
                self.mx.eval(value)
            except Exception as error:
                raise ValueError(f'Compute!{ref}: {error}') from error
            values[ref] = value
            shape = list(value.shape)
            sample = float(value.reshape(-1)[0].item()) if value.size else None
            if sample is not None and not math.isfinite(sample):
                sample = None
            elapsed = (time.perf_counter()-tick)*1000
            keep = (cell.layer is None or cell.layer==layer) and value.dtype==self.mx.float32 and value.nbytes<=4*1024*1024 and retained_bytes+value.nbytes<=32*1024*1024
            if keep:
                self.snapshots[ref] = {'shape':shape,'value':value,'name':cell.name}
                retained_bytes += value.nbytes
            ledger[ref] = {'shape':shape,'sample':sample,'elapsed_ms':round(elapsed,3),'captured':bool(keep),'status':'Calculated'}
            if ref==outputs['logits_ref']:
                self.last_logits = to_numpy(value).reshape(-1).astype(np.float64)
            if ref==outputs['probabilities_ref']:
                self.last_probabilities = to_numpy(value).reshape(-1).astype(np.float64)
            for dependency in parsed[ref].dependencies:
                counts[dependency]-=1
                if counts[dependency]==0:
                    values.pop(dependency,None)
        vocabulary=tokenizer.describe(ids)['vocabulary']
        if self.last_logits is None or self.last_probabilities is None or self.last_logits.shape!=(vocabulary,) or self.last_probabilities.shape!=(vocabulary,):
            raise ValueError('The output projection must produce one logit per vocabulary token.')
        if not np.isfinite(self.last_logits).all() or not np.isfinite(self.last_probabilities).all():
            raise ValueError('Spreadsheet formulas produced non-finite outputs.')
        self.graph = [{**vars(cell),'default_formula':cell.formula,'formula':overrides.get(cell.ref,cell.formula),**ledger.get(cell.ref,{'status':'Not needed by output','captured':False})} for cell in cells]
        best = np.argsort(self.last_logits)[-12:][::-1]
        return {'tokens':tokenizer.describe(ids)['tokens'],
                'candidates':[{'id':int(i),'text':tokenizer.piece(int(i)),'logit':float(self.last_logits[i]),'probability':float(self.last_probabilities[i])} for i in best],
                'elapsed_ms':round((time.perf_counter()-started)*1000,1),'vocabulary':len(self.last_logits),
                'trace_bytes':retained_bytes,'trace_errors':[],
                'activations':[{'name':ref,'label':item['name'],'shape':item['shape'],'rows':math.prod(item['shape'][:-1]) or 1,'cols':item['shape'][-1],'type':'F32','bytes':item['value'].nbytes} for ref,item in self.snapshots.items()],
                'backend':f'Spreadsheet · {backend_name(self.cpu)}',
                'source':'spreadsheet','precision':self.precision,'graph':self.graph,'outputs':outputs,'edited_cells':list(overrides),
                'eog':bool(tokenizer.is_eog(int(best[0])))}

    def tile(self,name,row,col,rows,cols):
        if name not in self.snapshots:
            raise ValueError('This cell was not retained. Select its layer and calculate again.')
        data = self.snapshots[name]['value']
        matrix = data.reshape(-1,data.shape[-1])
        if not 0<=row<matrix.shape[0] or not 0<=col<matrix.shape[1] or not 1<=rows<=64 or not 1<=cols<=64:
            raise ValueError('Invalid computed tensor tile.')
        values = to_numpy(matrix[row:row+rows,col:col+cols])
        # Masked attention cells contain -infinity by definition; display a string.
        display = [[float(v) if np.isfinite(v) else 'NaN' if np.isnan(v) else '-∞' if v<0 else '∞' for v in line] for line in values]
        return {'row':row,'col':col,'rows':values.shape[0],'cols':values.shape[1],'values':display,'source_bytes':values.nbytes}
