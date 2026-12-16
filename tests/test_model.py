import tempfile
import unittest
import weakref
from pathlib import Path
import numpy as np
from gguf import GGUFWriter, GGMLQuantizationType
from gguf.quants import quantize, dequantize
from gpuaxle.model import ModelFile


class TensorTiles(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)/'fixture.gguf'
        self.values = np.random.default_rng(42).normal(0, .1, (80, 256)).astype(np.float32)
        writer = GGUFWriter(str(self.path), 'llama')
        writer.add_name('Tile fixture')
        writer.add_tensor('f32', self.values)
        writer.add_tensor('f16', self.values.astype(np.float16))
        self.quant = quantize(self.values, GGMLQuantizationType.Q4_0)
        writer.add_tensor('q4', self.quant, raw_dtype=GGMLQuantizationType.Q4_0)
        writer.add_tensor('cube', self.values[:6].reshape(2, 3, 256))
        writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file(); writer.close()
        self.model = ModelFile(self.path)
        # Cleanups run in reverse order: release the mmap before deleting its file.
        self.addCleanup(setattr, self, 'model', None)

    def test_cleanup_releases_mapping_before_deleting_file(self):
        mapping = weakref.ref(self.model.reader.data)
        self.assertTrue(self.doCleanups())
        self.assertIsNone(mapping())
        self.assertFalse(self.path.exists())

    def test_unaligned_quant_blocks_and_last_row(self):
        tile = self.model.tile('q4', 77, 29, 8, 35)
        expected = dequantize(self.quant, GGMLQuantizationType.Q4_0)[77:80, 29:64]
        np.testing.assert_array_equal(tile['values'], expected)
        self.assertEqual(tile['source_bytes'], 3*2*18)
        self.assertLess(tile['source_bytes'], self.model.tensors['q4'].n_bytes)

    def test_float_and_flattened_higher_dimensions(self):
        for name in ('f32', 'f16', 'cube'):
            tile = self.model.tile(name, 2, 31, 3, 8)
            expected = self.values[2:5, 31:39]
            if name == 'f16': expected = expected.astype(np.float16).astype(np.float32)
            np.testing.assert_array_equal(tile['values'], expected)

    def test_bounds_and_read_only(self):
        for args in [('q4', -1, 0), ('q4', 80, 0), ('q4', 0, 256), ('q4', 0, 0, 65, 1)]:
            with self.assertRaises(ValueError): self.model.tile(*args)
        self.assertFalse(self.model.reader.data.flags.writeable)


if __name__ == '__main__':
    unittest.main()
