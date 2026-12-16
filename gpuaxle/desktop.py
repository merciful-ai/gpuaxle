"""Windows WebView2 / Linux GTK-WebKit desktop host for the same workbook."""
import argparse
import hmac
import json
import os
from pathlib import Path
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from .server import State, handler_for


def data_directory():
    if sys.platform == 'win32':
        return Path(os.environ.get('LOCALAPPDATA', Path.home()/'AppData/Local'))/'gpuaxle'
    if sys.platform == 'darwin':
        return Path.home()/'Library/Application Support/gpuaxle'
    return Path(os.environ.get('XDG_DATA_HOME', Path.home()/'.local/share'))/'gpuaxle'


def resource_directory():
    return Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent.parent))


class DesktopBridge:
    def __init__(self, state, origin, dialogs):
        self._state, self._origin, self._dialogs = state, origin, dialogs
        self._window = None
        self._quitting = False

    def _command(self, action, value=None):
        args = json.dumps([action] if value is None else [action, value])
        self._window.evaluate_js(f'window.gpuaxle.command(...{args})')

    def post_message(self, message):
        """Only the current local app session may invoke native file dialogs."""
        if (not isinstance(message, dict) or not isinstance(message.get('token'), str)
                or not hmac.compare_digest(message['token'], self._state.token)
                or self._window.get_current_url() != self._origin+'/?desktop=1'):
            raise ValueError('Local app session required.')
        action = message.get('action')
        if action == 'openModel':
            paths = self._window.create_file_dialog(self._dialogs.OPEN, file_types=('GGUF models (*.gguf)', 'All files (*.*)'))
            if paths:
                self._command('openPath', paths[0])
        elif action == 'importCSV':
            paths = self._window.create_file_dialog(self._dialogs.OPEN, file_types=('CSV files (*.csv)',))
            if paths:
                path = Path(paths[0])
                if path.stat().st_size > 5_000_000:
                    raise ValueError('CSV must be smaller than 5 MB.')
                self._command('importText', path.read_text(encoding='utf-8-sig'))
        elif action == 'exportCSV':
            text = message.get('text')
            if not isinstance(text, str) or len(text.encode()) > 5_000_000:
                raise ValueError('Invalid CSV export.')
            paths = self._window.create_file_dialog(self._dialogs.SAVE, save_filename='gpuaxle-worksheet.csv', file_types=('CSV files (*.csv)',))
            if paths:
                Path(paths[0]).write_text(text, encoding='utf-8')
        elif action == 'title':
            self._window.set_title(str(message.get('title', ''))[:200]+' — gpuaxle')
        elif action != 'ready':
            raise ValueError('Unknown desktop action.')

    def _on_closing(self):
        if self._quitting:
            return True
        # Native callbacks must return promptly; the UI thread services JS flush.
        self._quitting = True
        def flush_and_close():
            done = threading.Event()
            try:
                self._window.evaluate_js('window.gpuaxle ? window.gpuaxle.flush().then(() => true) : true', lambda _: done.set())
                done.wait(5)
            finally:
                self._window.destroy()
        threading.Thread(target=flush_and_close, daemon=True).start()
        return False


def main():
    parser = argparse.ArgumentParser(description='gpuaxle desktop workbook')
    parser.add_argument('--model')
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--smoke-test', type=Path, help='Write a native-window prediction report, then quit.')
    args = parser.parse_args()
    cuda_dll_directory = None
    if sys.platform == 'win32' and os.environ.get('CUDA_PATH'):
        directory = Path(os.environ['CUDA_PATH'])/'bin'
        if directory.is_dir():
            cuda_dll_directory = os.add_dll_directory(str(directory))
    import webview
    root = resource_directory()
    frozen = bool(getattr(sys, 'frozen', False))
    web_root = root/('web' if frozen else 'dist')
    if not (web_root/'index.html').is_file():
        raise SystemExit('Build the interface first: npm run build')
    demo = root/('models' if frozen else '.local/models')/'SmolLM2-135M-Instruct-Q4_K_M.gguf'
    state = State(cpu=args.cpu, data_dir=args.data_dir or data_directory(), demo=demo, web_root=web_root)
    for candidate in [args.model, state.read_saved('settings.json', {}).get('model'), str(demo)]:
        if candidate:
            try:
                state.open(candidate)
                break
            except (OSError, ValueError):
                if candidate == args.model:
                    raise
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(state))
    origin = f'http://127.0.0.1:{server.server_port}'
    bridge = DesktopBridge(state, origin, webview.FileDialog)
    window = webview.create_window('gpuaxle', origin+'/?desktop=1', js_api=bridge,
                                   width=1440, height=960, min_size=(1000, 680), background_color='#101b21')
    bridge._window = window
    window.events.closing += bridge._on_closing
    threading.Thread(target=server.serve_forever, daemon=True).start()
    smoke_result = {}
    if args.smoke_test:
        def smoke():
            try:
                deadline = time.monotonic()+90
                def wait_for(script):
                    while time.monotonic()<deadline:
                        if window.evaluate_js(script):
                            return
                        time.sleep(.1)
                    raise TimeoutError('Native smoke test timed out.')
                wait_for('Boolean(window.gpuaxle && window.gpuaxle.ready)')
                window.evaluate_js("window.gpuaxle.command('calculate'); true")
                wait_for("document.querySelector('#status').textContent.includes('cells evaluated')")
                window.evaluate_js("window.gpuaxle.command('prompt'); const cell = document.querySelector('#cell-address'); cell.value='B4'; cell.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true})); true")
                description = window.evaluate_js("document.querySelector('canvas').getAttribute('aria-description')")
                if 'Paris' not in str(description):
                    raise ValueError('The bundled demo did not predict Paris.')
                smoke_result.update(passed=True, backend=backend_name(args.cpu), next_token=description,
                                    native_engine='WebView2' if sys.platform=='win32' else 'GTK-WebKit')
            except Exception as error:
                smoke_result.update(passed=False,error=str(error))
            finally:
                args.smoke_test.mkdir(parents=True,exist_ok=True)
                (args.smoke_test/'report.json').write_text(json.dumps(smoke_result,indent=2)+'\n')
                bridge._on_closing()
        from .array_backend import backend_name
        window.events.loaded += lambda: threading.Thread(target=smoke,daemon=True).start()
    try:
        # Select only system engines; never silently fall back to an old browser.
        webview.start(gui='edgechromium' if sys.platform == 'win32' else 'gtk', debug=args.debug,
                      private_mode=True)
    finally:
        server.shutdown()
        server.server_close()
        with state.lock:
            for resource in [state.sheet, state.engine, state.tokenizer]:
                if resource:
                    resource.close()
    if args.smoke_test and not smoke_result.get('passed'):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
