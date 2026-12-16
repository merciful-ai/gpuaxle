import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from gpuaxle.server import State


class NativeSupport(unittest.TestCase):
    def test_workbook_survives_a_new_backend_state(self):
        with tempfile.TemporaryDirectory() as directory:
            workbook = [['A1', '=Prompt!B2'], ['PROMPT!B2', 'Hello model']]
            first = State(data_dir=directory)
            first.write_saved('workbook.json', workbook)
            self.assertEqual(State(data_dir=directory).read_saved('workbook.json'), workbook)

    def test_ollama_cloud_entries_are_skipped_and_local_gguf_is_discovered(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            root = home/'.ollama/models'
            cloud = root/'manifests/registry.ollama.ai/library/cloud-model/cloud'
            local = root/'manifests/registry.ollama.ai/library/llama3/latest'
            cloud.parent.mkdir(parents=True)
            local.parent.mkdir(parents=True)
            cloud.write_text(json.dumps({'layers': None}))
            digest = 'a'*64
            local.write_text(json.dumps({'layers': [{'mediaType':'application/vnd.ollama.image.model', 'digest':'sha256:'+digest}]}))
            blob = root/'blobs'/('sha256-'+digest)
            blob.parent.mkdir()
            blob.write_bytes(b'GGUFtest')
            with patch.object(Path, 'home', return_value=home):
                models = State().library()
            self.assertEqual(len(models), 1)
            self.assertEqual(models[0]['label'], 'llama3:latest')
            self.assertEqual(models[0]['path'], str(blob))


if __name__ == '__main__':
    unittest.main()
