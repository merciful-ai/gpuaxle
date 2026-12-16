import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
from gpuaxle.array_backend import array_backend, backend_name, to_numpy
from gpuaxle.desktop import DesktopBridge, data_directory


class PortableExecutor(unittest.TestCase):
    def test_portable_selection_and_stable_primitives(self):
        for system, machine in [('Windows','AMD64'),('Linux','x86_64'),('Linux','aarch64'),('Darwin','x86_64')]:
            with patch('platform.system',return_value=system), patch('platform.machine',return_value=machine), patch('gpuaxle.array_backend.cuda_module',return_value=None):
                self.assertEqual(backend_name(), 'CUDA unavailable')
                with self.assertRaisesRegex(ValueError,'NVIDIA'): array_backend()
                mx=array_backend(cpu=True)
                values=mx.array([[1000,999,float('-inf')]],dtype=mx.float32)
                output=mx.softmax(values)
                np.testing.assert_allclose(output,[[.7310586,.2689414,0]],atol=1e-6)
                np.testing.assert_allclose(mx.sigmoid(np.array([-1000,0,1000])),[0,.5,1])
        self.assertEqual(backend_name(cpu=True), 'NumPy CPU')


class NativeFiles(unittest.TestCase):
    def make_bridge(self, path):
        window=Mock()
        window.get_current_url.return_value='http://127.0.0.1:1234/?desktop=1'
        window.create_file_dialog.return_value=[str(path)]
        bridge=DesktopBridge(SimpleNamespace(token='secret'),'http://127.0.0.1:1234',SimpleNamespace(OPEN=1,SAVE=2))
        bridge._window=window
        return bridge,window

    def test_local_session_and_file_dialog_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'cells.csv'
            bridge,window=self.make_bridge(path)
            for message in [None,{}, {'action':'openModel','token':'wrong'}]:
                with self.assertRaisesRegex(ValueError,'session'): bridge.post_message(message)
            window.create_file_dialog.assert_not_called()
            bridge.post_message({'action':'exportCSV','token':'secret','text':'value,"with,comma"\n'})
            self.assertEqual(path.read_text(),'value,"with,comma"\n')
            bridge.post_message({'action':'importCSV','token':'secret'})
            script=window.evaluate_js.call_args.args[0]
            self.assertIn(json.dumps(path.read_text()),script)
            window.get_current_url.return_value='https://example.com/'
            with self.assertRaisesRegex(ValueError,'session'):
                bridge.post_message({'action':'openModel','token':'secret'})

    def test_platform_data_directories(self):
        with patch('sys.platform','win32'),patch.dict('os.environ',{'LOCALAPPDATA':'/temp/local'}):
            self.assertEqual(data_directory(),Path('/temp/local/gpuaxle'))
        with patch('sys.platform','linux'),patch.dict('os.environ',{'XDG_DATA_HOME':'/temp/data'}):
            self.assertEqual(data_directory(),Path('/temp/data/gpuaxle'))


if __name__ == '__main__':
    unittest.main()
