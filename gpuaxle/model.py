"""Read-only GGUF views. No weight-sized allocation or eager dequantization."""
from pathlib import Path
import math
import numpy as np
from gguf import GGUFReader, GGML_QUANT_SIZES
from gguf.quants import dequantize


class ModelFile:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise ValueError("Choose a local GGUF file.")
        with self.path.open('rb') as file:
            if file.read(4) != b'GGUF':
                raise ValueError("This file does not have a GGUF header.")
        try:
            self.reader = GGUFReader(self.path, mode='r')
        except (IndexError, OverflowError, TypeError, UnicodeDecodeError) as error:
            raise ValueError('The GGUF header or metadata is truncated or invalid.') from error
        if self.reader.byte_order == 'S':
            raise ValueError('Byte-swapped GGUF files are not supported by this POC viewer.')
        self.tensors = {t.name: t for t in self.reader.tensors}

    def metadata(self):
        fields = {}
        for key, field in self.reader.fields.items():
            # Tokenizer arrays can have hundreds of thousands of entries.
            if len(field.data) > 16:
                fields[key] = {'entries': len(field.data)}
            else:
                fields[key] = field.contents()
        return {
            'name': fields.get('general.name', self.path.name),
            'path': str(self.path), 'bytes': self.path.stat().st_size,
            'architecture': fields.get('general.architecture', 'unknown'),
            'parameters': sum(int(t.n_elements) for t in self.tensors.values()),
            'fields': fields,
            'tensors': [self.describe(t) for t in self.tensors.values()],
        }

    @staticmethod
    def describe(t):
        shape = [int(n) for n in reversed(t.shape)]
        return {'name': t.name, 'shape': shape, 'rows': math.prod(shape[:-1]) or 1,
                'cols': shape[-1], 'type': t.tensor_type.name,
                'bytes': int(t.n_bytes), 'offset': int(t.data_offset)}

    def tile(self, name, row=0, col=0, rows=32, cols=16):
        if name not in self.tensors:
            raise ValueError('Unknown tensor.')
        t = self.tensors[name]
        info = self.describe(t)
        if not 0 <= row < info['rows'] or not 0 <= col < info['cols']:
            raise ValueError('Coordinates outside the tensor.')
        if not 1 <= rows <= 64 or not 1 <= cols <= 64:
            raise ValueError('A tile must be between 1 and 64 rows and columns.')
        rows, cols = min(rows, info['rows']-row), min(cols, info['cols']-col)
        block, size = GGML_QUANT_SIZES[t.tensor_type]
        first, last = col // block, (col + cols + block - 1) // block
        # A flat view of the mmap, sliced to only the intersecting quant blocks.
        raw = t.data.view(np.uint8).reshape(info['rows'], -1)
        values = []
        for r in range(row, row+rows):
            segment = raw[r, first*size:last*size]
            decoded = dequantize(segment, t.tensor_type).reshape(-1)
            values.append(decoded[col-first*block:col-first*block+cols].tolist())
        return {'row': row, 'col': col, 'rows': rows, 'cols': cols,
                'values': values, 'source_bytes': rows*(last-first)*size,
                'block_elements': block, 'block_bytes': size, **{'tensor': info}}
