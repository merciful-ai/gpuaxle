"""Loopback-only server; serves a built UI and a deliberately small JSON API."""
import argparse
import json
import mimetypes
import os
from pathlib import Path
import secrets
import threading
import time
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
from .model import ModelFile


class State:
    def __init__(self, cpu=False, data_dir=None, demo=None, web_root=None):
        self.model = self.engine = self.tokenizer = self.sheet = self.activation_source = None
        self.progress = {'busy':False,'stage':'Ready','completed':0,'total':0,'detail':''}
        self.cpu = cpu
        self.data_dir = Path(data_dir).resolve() if data_dir else None
        self.demo = Path(demo).resolve() if demo else None
        self.web_root = Path(web_root).resolve() if web_root else (Path(__file__).parent.parent/'dist').resolve()
        if self.data_dir:
            self.data_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.token = secrets.token_urlsafe(32)

    def read_saved(self, name, default=None):
        if self.data_dir:
            try:
                return json.loads((self.data_dir/name).read_text())
            except (OSError, ValueError):
                pass
        return default

    def write_saved(self, name, value):
        if self.data_dir:
            temporary = self.data_dir/(name+'.tmp')
            temporary.write_text(json.dumps(value))
            temporary.replace(self.data_dir/name)

    def library(self):
        models = []
        if self.demo and self.demo.is_file():
            models.append({'label': 'SmolLM2 135M · bundled demo', 'path': str(self.demo), 'bytes': self.demo.stat().st_size})
        root = Path.home()/'.ollama/models'
        for manifest in sorted((root/'manifests/registry.ollama.ai/library').glob('*/*')):
            if not manifest.is_file():
                continue
            try:
                data = json.loads(manifest.read_text())
                for layer in data.get('layers') or []:
                    if layer.get('mediaType') != 'application/vnd.ollama.image.model':
                        continue
                    digest = layer.get('digest', '')
                    if not re.fullmatch(r'sha256:[a-f0-9]{64}', digest):
                        continue
                    path = root/'blobs'/digest.replace(':', '-')
                    if path.is_file():
                        with path.open('rb') as file:
                            if file.read(4) == b'GGUF':
                                models.append({'label': f'{manifest.parent.name}:{manifest.name}', 'path': str(path), 'bytes': path.stat().st_size})
            except (OSError, ValueError, AttributeError):
                continue
        return models

    def open(self, path):
        self.set_progress('Opening model',0,1,str(path))
        try:
            model = ModelFile(path)
        except Exception:
            self.set_progress('Ready',1,1,'',busy=False)
            raise
        if self.engine:
            self.engine.close()
            self.engine = None
        if self.tokenizer:
            self.tokenizer.close()
            self.tokenizer = None
        if self.sheet:
            self.sheet.close()
            self.sheet = None
        self.activation_source = None
        self.model = model
        self.write_saved('settings.json', {'model': str(model.path)})
        self.set_progress('Ready',1,1,'',busy=False)
        return self.describe_model()

    def set_progress(self, stage, completed, total, detail, busy=True):
        self.progress = {'busy':busy,'stage':stage,'completed':completed,'total':total,'detail':detail}

    def describe_model(self):
        if not self.model:
            return None
        from .tensor_sheet import support
        from .array_backend import backend_name
        capability = {**support(self.model), 'executor':backend_name(self.cpu)}
        if capability['supported'] and capability['executor'] == 'CUDA unavailable':
            capability.update(supported=False, reason='GPU calculation requires an NVIDIA CUDA GPU and CuPy. Install requirements-cuda.txt or explicitly launch with --cpu.')
        return {**self.model.metadata(),'sheet_support':capability}

    def get_tokenizer(self):
        if not self.model:
            raise ValueError('Open a GGUF model first.')
        if self.tokenizer is None:
            self.set_progress('Loading tokenizer',0,1,'Vocabulary only')
            from .tokenizer import Tokenizer
            self.tokenizer = Tokenizer(self.model.path)
        return self.tokenizer

    def predict(self, body):
        if not self.model:
            raise ValueError('Open a GGUF model first.')
        prompt, layer = body.get('prompt'), body.get('layer',0)
        if not isinstance(prompt,str) or len(prompt.encode())>32768:
            raise ValueError('Prompt must be at most 32 KiB.')
        metadata=self.model.metadata()
        blocks=metadata['fields'].get(metadata['architecture']+'.block_count',0)
        if not isinstance(layer,int) or not 0<=layer<blocks:
            raise ValueError('Choose a valid layer index.')
        tokenizer=self.get_tokenizer()
        ids=body.get('token_ids')
        if ids is None:
            ids=[t['id'] for t in tokenizer.tokenize(prompt)['tokens']]
        tokenizer.describe(ids)
        mode=body.get('mode','spreadsheet')
        self.set_progress('Preparing calculation',0,1,mode)
        self.activation_source=None
        try:
            if mode=='spreadsheet':
                if self.sheet is None:
                    from .tensor_sheet import TensorSheet
                    self.sheet=TensorSheet(self.model,cpu=self.cpu,progress=self.set_progress)
                result=self.sheet.predict(ids,tokenizer,layer=layer,overrides=body.get('formulas',{}))
                self.activation_source=self.sheet
            elif mode=='reference':
                if self.engine is None:
                    self.set_progress('Loading llama.cpp reference',0,0,'Native model executor')
                    from .engine import Engine
                    self.engine=Engine(self.model.path,gpu_layers=0 if self.cpu else -1)
                result=self.engine.predict(prompt or ' ',layer=layer,token_ids=ids)
                self.activation_source=self.engine
            else:
                raise ValueError('Unknown calculation engine.')
            return result
        finally:
            self.set_progress('Ready',1,1,'',busy=False)


def handler_for(state):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, payload):
            data = json.dumps(payload, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(data)

        def valid_host(self):
            return self.headers.get('Host', '').split(':')[0] in ('127.0.0.1', 'localhost')

        def do_GET(self):
            if not self.valid_host():
                return self.reply(403, {'error': 'Loopback host required.'})
            url = urlparse(self.path)
            if url.path == '/api/session':
                return self.reply(200, {'token': state.token})
            if url.path.startswith('/api/'):
                if self.headers.get('X-Gpuaxle-Token') != state.token:
                    return self.reply(403, {'error': 'Reload the app to establish a local session.'})
                if url.path=='/api/progress':
                    return self.reply(200,state.progress)
                try:
                    with state.lock:
                        if url.path == '/api/model':
                            return self.reply(200, state.describe_model())
                        if url.path == '/api/plan':
                            if not state.model:
                                raise ValueError('Open a model first.')
                            from .tensor_sheet import plan
                            count=int(parse_qs(url.query).get('tokens',[1])[0])
                            if not 1<=count<=512:
                                raise ValueError('A computation plan needs 1–512 tokens.')
                            cells,outputs=plan(state.model,count)
                            return self.reply(200,{'cells':[vars(c) for c in cells],'outputs':outputs})
                        if url.path == '/api/library':
                            return self.reply(200, state.library())
                        if url.path == '/api/workbook':
                            return self.reply(200, state.read_saved('workbook.json'))
                        if url.path == '/api/tile':
                            if not state.model:
                                raise ValueError('Open a model first.')
                            q = parse_qs(url.query)
                            name = q.get('name', [''])[0]
                            args = [int(q.get(k, [v])[0]) for k, v in [('row', 0), ('col', 0), ('rows', 32), ('cols', 16)]]
                            source = state.activation_source if q.get('source') == ['activation'] else state.model
                            if source is None:
                                raise ValueError('Run a prediction first.')
                            return self.reply(200, source.tile(name, *args))
                    return self.reply(404, {'error': 'Unknown API endpoint.'})
                except (ValueError, KeyError, NotImplementedError, OSError) as error:
                    return self.reply(400, {'error': str(error)})
            root = state.web_root
            target = (root/url.path.lstrip('/')).resolve()
            if not target.is_relative_to(root):
                return self.reply(404, {'error': 'Not found.'})
            if url.path == '/':
                target = root/'index.html'
            if not target.is_file():
                return self.reply(404, {'error': 'Build the UI with npm run build, or use the Vite dev server.'})
            data = target.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', mimetypes.guess_type(target.name)[0] or 'application/octet-stream')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if not self.valid_host() or self.headers.get('X-Gpuaxle-Token') != state.token:
                return self.reply(403, {'error': 'Local session required.'})
            try:
                size = int(self.headers.get('Content-Length', 0))
                limit = 5_000_000 if self.path == '/api/workbook' else 65536
                if not 0 < size <= limit:
                    raise ValueError('Request too large or empty.')
                body = json.loads(self.rfile.read(size))
                with state.lock:
                    if self.path == '/api/workbook':
                        if not isinstance(body, list) or len(body) > 31000:
                            raise ValueError('Invalid worksheet data.')
                        for entry in body:
                            if not isinstance(entry, list) or len(entry) != 2 or not all(isinstance(v, str) for v in entry):
                                raise ValueError('Invalid cell entry.')
                            key, value = entry
                            match = re.fullmatch(r'([A-Z])([1-9][0-9]{0,3})', key)
                            special=key in ('PROMPT!B2','MODEL!A1') or bool(re.fullmatch(r'PROMPT!C(?:[9]|[1-9][0-9]{1,2})',key)) or bool(re.fullmatch(r'COMPUTE!B[1-9][0-9]{0,3}',key))
                            if not special and (not match or int(match[2]) > 1000):
                                raise ValueError('Cell outside worksheet bounds.')
                            if len(value) > 50000:
                                raise ValueError('Cell value too long.')
                        state.write_saved('workbook.json', body)
                        return self.reply(200, {'saved': state.data_dir is not None})
                    if self.path == '/api/open':
                        return self.reply(200, state.open(body['path']))
                    if self.path == '/api/tokenize':
                        try:
                            return self.reply(200, state.get_tokenizer().tokenize(body.get('prompt')))
                        finally:
                            state.set_progress('Ready',1,1,'',busy=False)
                    if self.path == '/api/decode':
                        try:
                            return self.reply(200,state.get_tokenizer().describe(body.get('token_ids')))
                        finally:
                            state.set_progress('Ready',1,1,'',busy=False)
                    if self.path == '/api/predict':
                        return self.reply(200,state.predict(body))
                return self.reply(404, {'error': 'Unknown API endpoint.'})
            except (ValueError, KeyError, TypeError, NotImplementedError, OSError) as error:
                return self.reply(400, {'error': str(error)})
    return Handler


def main():
    parser = argparse.ArgumentParser(description='Open a model, see the numbers.')
    parser.add_argument('--model', help='Local GGUF path (also accepts a GGUF Ollama blob).')
    parser.add_argument('--cpu', action='store_true', help='Use CPU inference instead of requesting GPU offload.')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--data-dir', help='Optional application data directory for workbook and model preferences.')
    parser.add_argument('--web-root', help='Built web assets, used by the native app bundle.')
    parser.add_argument('--demo', help='Optional bundled demo GGUF.')
    parser.add_argument('--ready-file', help='Write native-app startup information atomically.')
    parser.add_argument('--parent-pid', type=int, help='Exit if the owning native application exits.')
    args = parser.parse_args()
    state = State(cpu=args.cpu, data_dir=args.data_dir, demo=args.demo, web_root=args.web_root)
    if args.model:
        state.open(args.model)
    else:
        saved = state.read_saved('settings.json', {})
        candidates = [saved.get('model'), args.demo]
        for candidate in candidates:
            if candidate:
                try:
                    state.open(candidate)
                    break
                except (OSError, ValueError):
                    continue
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(state))
    origin = f'http://127.0.0.1:{server.server_port}'
    if args.ready_file:
        destination = Path(args.ready_file)
        temporary = destination.with_suffix('.tmp')
        temporary.write_text(json.dumps({'url': origin, 'pid': os.getpid()}))
        temporary.replace(destination)
    if args.parent_pid:
        def watch_parent():
            while True:
                time.sleep(1)
                try:
                    os.kill(args.parent_pid, 0)
                except ProcessLookupError:
                    os._exit(0)
        threading.Thread(target=watch_parent, daemon=True).start()
    print(f'gpuaxle is ready at {origin}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if state.engine:
            state.engine.close()
        if state.tokenizer:
            state.tokenizer.close()
        if state.sheet:
            state.sheet.close()


if __name__ == '__main__':
    main()
