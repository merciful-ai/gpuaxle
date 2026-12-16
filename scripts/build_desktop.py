"""Native Windows folder build, or Linux source app using system GTK/WebKit.

Run on the target OS. Never publishes or uploads a build. Linux deliberately
uses the distro's Python/GTK/WebKit rather than freezing those shared libraries.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from build_macos import licenses

ROOT = Path(__file__).resolve().parent.parent


def run(*args):
    subprocess.run([str(arg) for arg in args], cwd=ROOT, check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-demo', action='store_true')
    args=parser.parse_args()
    if sys.platform not in ('win32','linux'):
        raise SystemExit('Run on Windows or Linux; macOS uses scripts/build_macos.py.')
    run('npm.cmd' if sys.platform=='win32' else 'npm', 'run', 'build')
    destination=ROOT/'release'/('gpuaxle-windows' if sys.platform=='win32' else 'gpuaxle-linux')
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    if sys.platform=='win32':
        command=[sys.executable,'-m','PyInstaller','--noconfirm','--clean','--onedir','--windowed',
                 '--name','gpuaxle','--distpath',str(ROOT/'release/.windows-build'),
                 '--workpath',str(ROOT/'.local/desktop-work'),'--specpath',str(ROOT/'.local'),
                 '--paths',str(ROOT),'--collect-all','llama_cpp','--collect-all','gguf',
                 '--collect-all','webview','--collect-all','cupy','--collect-all','cupy_backends',
                 '--collect-all','fastrlock','--add-data',str(ROOT/'dist')+';web',
                 '--exclude-module','tkinter','--exclude-module','readline','--exclude-module','rlcompleter',
                 '--exclude-module','PyQt6','--exclude-module','PySide6',str(ROOT/'native/desktop.py')]
        run(*command)
        built=ROOT/'release/.windows-build/gpuaxle'
        shutil.copytree(built,destination,dirs_exist_ok=True)
        shutil.rmtree(built.parent)
        payload=destination/'_internal'
        # Use the user's CUDA toolkit. Do not accidentally redistribute toolkit
        # DLLs discovered by the freezer while resolving extension dependencies.
        cuda_prefixes=('cublas','cudart','cufft','curand','cusolver','cusparse','nvrtc','nvjitlink','nvtoolsext')
        for binary in payload.rglob('*.dll'):
            if binary.name.lower().startswith(cuda_prefixes):
                binary.unlink()
    else:
        shutil.copytree(ROOT/'gpuaxle',destination/'gpuaxle',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(ROOT/'dist',destination/'dist')
        for name in ['requirements.txt','requirements-desktop.txt','requirements-cuda.txt']:
            shutil.copy2(ROOT/name,destination/name)
        setup=destination/'setup.sh'
        setup.write_text('#!/usr/bin/env bash\nset -euo pipefail\ncd "$(dirname "$0")"\npython3 -m venv --system-site-packages .venv\n.venv/bin/python -m pip install -r requirements-cuda.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu\n')
        setup.chmod(0o755)
        launcher=destination/'gpuaxle.sh'
        launcher.write_text('#!/usr/bin/env bash\nset -euo pipefail\ncd "$(dirname "$0")"\nexec .venv/bin/python -m gpuaxle.desktop "$@"\n')
        launcher.chmod(0o755)
        # Desktop file paths are quoted according to the Desktop Entry spec.
        quoted=str(launcher).replace('\\','\\\\').replace('"','\\"').replace('`','\\`').replace('$','\\$').replace('%','%%')
        entry=destination/'gpuaxle.desktop'
        entry.write_text('[Desktop Entry]\nType=Application\nName=gpuaxle\nComment=Compute language models in a spreadsheet\nExec="'+quoted+'"\nTerminal=false\nCategories=Education;Science;\n')
        entry.chmod(0o755)
        (destination/'README.txt').write_text('Install system GTK/WebKit and CUDA as described in BUILDING.md in the source repository. Run ./setup.sh once, then ./gpuaxle.sh or gpuaxle.desktop. Regenerate the desktop entry if you move this folder. --cpu explicitly selects CPU fallback.\n')
        payload=destination
    licenses(destination/'Licenses', bundle_python=sys.platform=='win32')
    if args.with_demo:
        demo=ROOT/'.local/models/SmolLM2-135M-Instruct-Q4_K_M.gguf'
        if not demo.is_file():
            raise SystemExit('Download the demo with scripts/download_demo.py first.')
        # Source Linux host discovers demo under .local/models.
        target=payload/('models' if sys.platform=='win32' else '.local/models')
        target.mkdir(parents=True,exist_ok=True)
        shutil.copy2(demo,target/demo.name)
    print(f'Ready: {destination}')


if __name__=='__main__':
    main()
