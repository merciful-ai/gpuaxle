"""Opt-in integration check against a real GGUF, including a logit reconstruction.

GPUAXLE_TEST_MODEL=/path/model.gguf GPUAXLE_TEST_GPU=1 python -m unittest discover -s tests
"""
import os
import unittest
import numpy as np
from gpuaxle.model import ModelFile


@unittest.skipUnless(os.environ.get('GPUAXLE_TEST_MODEL'), 'Set GPUAXLE_TEST_MODEL to test real inference.')
class RealInference(unittest.TestCase):
    def test_prediction_and_exposed_output_projection(self):
        from gpuaxle.engine import Engine
        model = ModelFile(os.environ['GPUAXLE_TEST_MODEL'])
        engine = Engine(model.path, gpu_layers=-1 if os.environ.get('GPUAXLE_TEST_GPU') else 0)
        try:
            first = engine.predict('The capital of France is', layer=0)
            self.assertGreater(len(first['tokens']), 1)
            self.assertGreater(len(first['activations']), 4)
            self.assertFalse(first['trace_errors'])
            self.assertLessEqual(first['trace_bytes'], 16*1024*1024)
            self.assertLessEqual(sum(c['probability'] for c in first['candidates']), 1.00000001)
            self.assertGreater(first['candidates'][0]['probability'], 0)
            self.assertIn('result_norm', engine.snapshots)
            hidden = engine.snapshots['result_norm']['data'][-1]
            output = 'output.weight' if 'output.weight' in model.tensors else 'token_embd.weight'
            token = first['candidates'][0]['id']
            weight = np.concatenate([np.array(model.tile(output, token, c, 1, min(64,len(hidden)-c))['values'][0]) for c in range(0,len(hidden),64)])
            reconstructed = float(np.dot(hidden.astype(np.float64), weight))
            self.assertAlmostEqual(reconstructed, first['candidates'][0]['logit'], delta=.06)
            second = engine.predict('One plus one equals', layer=0)
            self.assertNotEqual([t['id'] for t in first['tokens']], [t['id'] for t in second['tokens']])
            print(f"\nReal inference: {first['elapsed_ms']} ms; {len(first['activations'])} activations; top token={first['candidates'][0]['text']!r}; logit reconstruction error={abs(reconstructed-first['candidates'][0]['logit']):.6f}")
        finally:
            engine.close()


if __name__ == '__main__':
    unittest.main()
