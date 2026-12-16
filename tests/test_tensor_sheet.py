"""Formula-graph validation plus opt-in numerical/causal Metal checks."""
import os
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from gpuaxle.tensor_sheet import Cell, Formula, compile_plan, plan, TensorSheet
from gpuaxle.array_backend import to_numpy


class TensorFormulas(unittest.TestCase):
    def test_parser_references_and_safe_primitive_dispatch(self):
        formula=Formula('=ADD(B2,SCALE(B1,-0.5))')
        self.assertEqual(formula.dependencies,{'B1','B2'})
        self.assertEqual(formula.evaluate({'B1':4,'B2':3},{'ADD':lambda a,b:a+b,'SCALE':lambda a,b:a*b}),1)
        for text in ['=__import__("os")','=B1.__class__','=WEIGHT(B1)','=sum([1,2])']:
            with self.assertRaises(ValueError): Formula(text)

    def test_dependencies_are_executed_from_edited_formulas(self):
        cells=[Cell('B1','Input','=TOKENS("Prompt!C9:C9")'),Cell('B2','First','=SCALE(B1,2)'),Cell('B3','Output','=SCALE(B2,3)')]
        _,original=compile_plan(cells,'B3',{})
        _,edited=compile_plan(cells,'B3',{'B3':'=IDENTITY(B1)'})
        self.assertEqual(original,['B1','B2','B3'])
        self.assertEqual(edited,['B1','B3'])
        with self.assertRaisesRegex(ValueError,'Circular'):compile_plan(cells,'B3',{'B2':'=IDENTITY(B3)'})
        with self.assertRaisesRegex(ValueError,'protected'):compile_plan(cells,'B3',{'B1':'=IDENTITY(B2)'})

    def test_plan_covers_complete_standard_llama_forward_pass(self):
        fields={'general.architecture':'llama','llama.block_count':2,'llama.attention.head_count':2,'llama.attention.head_count_kv':1,'llama.embedding_length':8}
        model=SimpleNamespace(metadata=lambda:{'fields':fields},tensors={'token_embd.weight':SimpleNamespace(n_elements=64)})
        cells,output=plan(model,3)
        self.assertEqual(cells[0].formula,'=TOKENS("Prompt!C9:C11")')
        self.assertEqual(len([cell for cell in cells if 'causal attention mask' in cell.name]),2)
        self.assertEqual(cells[-1].formula,f'=SOFTMAX({output["logits_ref"]})')
        _,order=compile_plan(cells,output['probabilities_ref'],{})
        self.assertEqual(len(order),len(cells))


@unittest.skipUnless(os.environ.get('GPUAXLE_TEST_SHEET_MODEL'),'Set GPUAXLE_TEST_SHEET_MODEL for the real GPU formula-executor test.')
class RealTensorSpreadsheet(unittest.TestCase):
    def test_numerics_causality_edits_and_autoregressive_chain(self):
        from gpuaxle.model import ModelFile
        from gpuaxle.tokenizer import Tokenizer
        from gpuaxle.engine import Engine
        model=ModelFile(os.environ['GPUAXLE_TEST_SHEET_MODEL'])
        tokenizer=Tokenizer(model.path)
        cpu=os.environ.get('GPUAXLE_TEST_CPU') == '1'
        sheet=TensorSheet(model,cpu=cpu)
        reference=Engine(model.path,gpu_layers=0 if cpu else -1)
        reports=[]
        try:
            for prompt in ['The capital of France is','One plus one equals','Once upon a time']:
                ids=[t['id'] for t in tokenizer.tokenize(prompt)['tokens']]
                with patch('llama_cpp.llama_cpp.llama_decode',side_effect=AssertionError('Spreadsheet prediction must not call llama_decode')):
                    result=sheet.predict(ids,tokenizer)
                native=reference.predict(prompt,token_ids=ids)
                actual=sheet.last_logits.copy()
                expected=reference.last_logits
                error=float(np.sqrt(np.mean((actual-expected)**2)))
                native_probs=np.exp(expected-expected.max());native_probs/=native_probs.sum()
                variation=float(np.abs(sheet.last_probabilities-native_probs).sum()/2)
                # CPU llama.cpp uses quantized activation dot products; the
                # sheet expands weights and performs float array arithmetic.
                self.assertLess(error,.4 if cpu else .1)
                self.assertLess(variation,.1 if cpu else .03)
                self.assertEqual(result['candidates'][0]['id'],native['candidates'][0]['id'])
                self.assertAlmostEqual(float(sheet.last_probabilities.sum()),1,places=5)
                reports.append({'prompt':prompt,'sheet_top':result['candidates'][0]['text'],'native_top':native['candidates'][0]['text'],'logit_rmse':error,'probability_total_variation':variation})
            ids=[t['id'] for t in tokenizer.tokenize('The capital of France is')['tokens']]
            baseline=sheet.predict(ids,tokenizer)
            baseline_logits=sheet.last_logits.copy()
            norm_ref=baseline['outputs']['norm_ref']
            prefix_before=to_numpy(sheet.snapshots[norm_ref]['value'])[:-1].copy()
            changed=ids[:-1]+[tokenizer.tokenize(' Germany')['tokens'][-1]['id']]
            sheet.predict(changed,tokenizer)
            prefix_after=to_numpy(sheet.snapshots[norm_ref]['value'])[:-1]
            np.testing.assert_allclose(prefix_before,prefix_after,atol=1e-5,rtol=1e-5)
            self.assertGreater(float(np.linalg.norm(sheet.last_logits-baseline_logits)),.1)
            residual=next(cell for cell in baseline['graph'] if cell['name']=='Layer 0 · attention residual addition')
            altered=sheet.predict(ids,tokenizer,overrides={residual['ref']:'=IDENTITY(B2)'})
            self.assertGreater(float(np.linalg.norm(sheet.last_logits-baseline_logits)),.1)
            self.assertEqual(next(cell for cell in altered['graph'] if cell['ref']=='B3')['status'],'Not needed by output')
            chain=ids[:]
            for _ in range(3):
                step=sheet.predict(chain,tokenizer)
                self.assertEqual([t['id'] for t in step['tokens']],chain)
                chain.append(step['candidates'][0]['id'])
            self.assertEqual(chain[:len(ids)],ids)
            print('\nSPREADSHEET VALIDATION',reports,'generated:',tokenizer.describe(chain)['text'])
            if os.environ.get('GPUAXLE_VALIDATION_REPORT'):
                from gpuaxle.array_backend import backend_name
                destination=Path(os.environ['GPUAXLE_VALIDATION_REPORT'])
                destination.parent.mkdir(parents=True,exist_ok=True)
                destination.write_text(json.dumps({
                    'model':model.metadata()['name'],
                    'model_sha256':hashlib.sha256(model.path.read_bytes()).hexdigest(),
                    'executor':backend_name(cpu),'precision':sheet.precision,
                    'comparisons':reports,'generated_text':tokenizer.describe(chain)['text'],
                    'checks':{'llama_decode_disabled':True,'causality':True,'formula_intervention':True,'exact_token_chain':True},
                },indent=2)+'\n')
        finally:
            reference.close();sheet.close();tokenizer.close()


if __name__=='__main__':unittest.main()
