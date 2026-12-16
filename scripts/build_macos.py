"""Build an arm64 AppKit/WKWebView app with a frozen, self-contained backend.

Run with .venv/bin/python scripts/build_macos.py. No signing identity is needed
for local use; the generated bundle is ad-hoc signed, not notarized.
"""
import argparse
import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import re
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
LOCAL = ROOT/'.local'


def run(*args, **kwargs):
    print('+', ' '.join(str(v) for v in args), flush=True)
    subprocess.run([str(v) for v in args], cwd=ROOT, check=True, **kwargs)


def licenses(destination, bundle_python=True):
    destination.mkdir(parents=True, exist_ok=True)
    from audit_licenses import inventory
    evidence = inventory()
    included = {item['name'] for item in evidence['python']}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata['Name']
        if name not in included:
            continue
        for file in distribution.files or []:
            if not any(part.lower().startswith(('license', 'licence', 'copying', 'notice', 'authors')) for part in file.parts):
                continue
            original = Path(distribution.locate_file(file))
            if original.is_file():
                relative = str(file).split('.dist-info/', 1)[1] if '.dist-info/' in str(file) else 'package-files/'+str(file)
                if '..' in Path(relative).parts:
                    continue
                target = destination/name/relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(original, target)
    # CPython and the small Vite runtime helper also retain their notices.
    python_license = next((p for p in [Path(sysconfig.get_path('stdlib'))/'LICENSE.txt',
                                      Path(sys.base_prefix)/'LICENSE.txt'] if p.is_file()), None)
    if bundle_python and python_license is None:
        raise SystemExit('CPython license text not found; refusing to create a bundle without it.')
    for source, name in [(python_license, 'Python-LICENSE.txt'),
                         (ROOT/'node_modules/vite/LICENSE.md', 'Vite-LICENSE.md'),
                         (ROOT/'native/licenses/SmolLM2-LICENSE.txt', 'SmolLM2-LICENSE.txt'),
                         (ROOT/'native/licenses/SmolLM2-model-card.md', 'SmolLM2-model-card.md')]:
        if source is not None and source.is_file():
            shutil.copy2(source, destination/name)
    for name in ['LICENSE', 'THIRD_PARTY_NOTICES.md', 'BUILDING.md']:
        shutil.copy2(ROOT/name, destination/name)
    shutil.copytree(ROOT/'native/licenses', destination/'upstream', dirs_exist_ok=True)
    # gguf's transitive dependencies include file-level copyleft. Frozen bytecode
    # and certificate data need accompanying preferred source and MPL notices.
    for package in ['certifi', 'tqdm']:
        distribution = importlib.metadata.distribution(package)
        source = Path(distribution.locate_file(package))
        if not source.is_dir():
            raise SystemExit(f'MPL source missing for {package}.')
        target = destination/'Sources'/f'{package}-{distribution.version}'
        shutil.copytree(source, target/package, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        (target/'SOURCE.txt').write_text(f'Unmodified installed source for {package} {distribution.version}.\nMPL-covered files remain available under MPL-2.0; see ../../upstream/MPL-2.0.txt and the package notices.\nhttps://pypi.org/project/{package}/{distribution.version}/#files\n')
    (destination/'inventory.json').write_text(json.dumps(evidence, indent=2)+'\n')
    # Preserve notices for non-Python shared libraries collected from Homebrew.
    for package in ['openssl@3', 'xz', 'gettext']:
        prefix = Path('/opt/homebrew/opt')/package
        if not prefix.exists():
            continue
        for source in list(prefix.glob('LICENSE*'))+list(prefix.glob('COPYING*'))+list((prefix/'share/doc'/package).glob('COPYING*')):
            if source.is_file():
                target = destination/'native-libraries'/package/source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        recipe = prefix/'.brew'/(package+'.rb')
        if recipe.is_file():
            target = destination/'native-libraries'/package/'homebrew-formula.rb'
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(recipe, target)


def native_library_sources(backend, destination):
    """Keep corresponding source beside the dynamically linked LGPL libintl."""
    if not (backend/'_internal/libintl.8.dylib').is_file():
        return
    recipe = Path('/opt/homebrew/opt/gettext/.brew/gettext.rb')
    if not recipe.is_file():
        raise SystemExit('libintl was bundled but its Homebrew source recipe is unavailable.')
    text = recipe.read_text()
    url = re.search(r'^\s*url "(https://[^"]+)"', text, re.M)[1]
    expected = re.search(r'^\s*sha256 "([a-f0-9]{64})"', text, re.M)[1]
    name = url.rsplit('/', 1)[-1]
    source = LOCAL/'native-sources'/name
    source.parent.mkdir(parents=True, exist_ok=True)
    def digest(path):
        result = hashlib.sha256()
        with path.open('rb') as file:
            for chunk in iter(lambda: file.read(1024*1024), b''):
                result.update(chunk)
        return result.hexdigest()
    if not source.is_file() or digest(source) != expected:
        print(f'Downloading corresponding libintl source: {url}', flush=True)
        temporary = source.with_suffix('.part')
        try:
            with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as file:
                shutil.copyfileobj(response, file)
            if digest(temporary) != expected:
                raise RuntimeError('Native library source SHA-256 mismatch.')
            temporary.replace(source)
        finally:
            temporary.unlink(missing_ok=True)
    directory = destination/'native-libraries/gettext'
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, directory/name)
    with tarfile.open(source) as archive:
        for member in archive.getmembers():
            if member.isfile() and member.name.endswith('/COPYING.LIB'):
                content = archive.extractfile(member)
                if content:
                    (directory/'COPYING.LIB').write_bytes(content.read())
                    break
    (directory/'SOURCE.txt').write_text(f'Bundled dynamic library: libintl.8.dylib\nSource: {url}\nSHA-256: {expected}\nHomebrew build recipe: homebrew-formula.rb\nThe library remains dynamically replaceable; re-sign the local app after replacing native binaries.\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-backend', action='store_true', help='Reuse the last frozen backend when only Swift/UI changed.')
    args = parser.parse_args()
    if sys.platform != 'darwin' or os.uname().machine != 'arm64':
        raise SystemExit('The macOS build requires Apple silicon.')
    LOCAL.mkdir(exist_ok=True)
    run('npm', 'run', 'build')
    backend = LOCAL/'native-backend/gpuaxle-backend'
    if not args.skip_backend or not backend.is_dir():
        log = LOCAL/'pyinstaller-build.log'
        with log.open('w') as output:
            try:
                run(sys.executable, '-m', 'PyInstaller', '--noconfirm', '--onedir',
                    '--name', 'gpuaxle-backend', '--distpath', LOCAL/'native-backend',
                    '--workpath', LOCAL/'pyinstaller-work', '--specpath', LOCAL,
                    '--paths', ROOT, '--collect-all', 'llama_cpp', '--collect-all', 'gguf', '--collect-all', 'mlx',
                    '--copy-metadata', 'gguf', '--copy-metadata', 'llama-cpp-python',
                    '--copy-metadata', 'mlx', '--copy-metadata', 'mlx-metal',
                    '--exclude-module', 'tkinter', '--exclude-module', 'readline',
                    '--exclude-module', 'rlcompleter', ROOT/'native/backend_entry.py',
                    stdout=output, stderr=subprocess.STDOUT,
                    env={**os.environ, 'PYINSTALLER_CONFIG_DIR': str(LOCAL/'pyinstaller-cache')})
            except subprocess.CalledProcessError:
                print(log.read_text()[-10000:])
                raise
        print(f'Frozen backend built. Log: {log}', flush=True)
    demo = LOCAL/'models/SmolLM2-135M-Instruct-Q4_K_M.gguf'
    if not demo.is_file():
        raise SystemExit('Download the demo first: .venv/bin/python scripts/download_demo.py')
    app = ROOT/'release/gpuaxle.app'
    if app.exists():
        shutil.rmtree(app)
    macos, resources = app/'Contents/MacOS', app/'Contents/Resources'
    macos.mkdir(parents=True)
    resources.mkdir(parents=True)
    shutil.copy2(ROOT/'native/macos/Info.plist', app/'Contents/Info.plist')
    shutil.copytree(backend, resources/'backend', symlinks=True)
    shutil.copytree(ROOT/'dist', resources/'web')
    (resources/'models').mkdir()
    shutil.copy2(demo, resources/'models'/demo.name)
    licenses(resources/'Licenses')
    native_library_sources(backend, resources/'Licenses')
    cache = LOCAL/'swift-cache'
    cache.mkdir(exist_ok=True)
    run('xcrun', 'swiftc', ROOT/'native/macos/App.swift', '-o', macos/'gpuaxle',
        '-framework', 'AppKit', '-framework', 'WebKit', '-module-cache-path', cache,
        '-target', 'arm64-apple-macos15.0', '-O')
    run('xcrun', 'swiftc', ROOT/'native/macos/Icon.swift', '-o', LOCAL/'make-icon',
        '-framework', 'AppKit', '-module-cache-path', cache,
        '-target', 'arm64-apple-macos15.0')
    iconset = LOCAL/'AppIcon.iconset'
    run(LOCAL/'make-icon', iconset)
    run('iconutil', '-c', 'icns', iconset, '-o', resources/'AppIcon.icns')
    run('codesign', '--force', '--deep', '--sign', '-', app)
    run('codesign', '--verify', '--deep', '--strict', '--verbose=2', app)
    print(f'\nReady: {app}\nLaunch with: open {app}', flush=True)


if __name__ == '__main__':
    main()
