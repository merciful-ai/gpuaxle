# Building and running

Python 3.10+ and Node 22.18+ are required. The Apple silicon path is tested; Windows/Linux hosts and CUDA execution remain experimental. GPU execution is the default. `--cpu` explicitly selects NumPy for testing or unsupported hardware.

## macOS (Apple silicon, macOS 15+)

Install Xcode Command Line Tools, then:

```sh
bash scripts/setup.sh
.venv/bin/python scripts/download_demo.py
.venv/bin/python -m pip install -r requirements-build.txt
npm run build:mac
open release/gpuaxle.app
```

The build freezes the Python helper with PyInstaller and compiles the Swift host. The app contains the UI, runtime, demo model and license resources. Outputs are in `release/`; caches are in `.local/`.

For UI/Swift-only changes, `.venv/bin/python scripts/build_macos.py --skip-backend` reuses the frozen helper. Rebuild it after Python changes. The app is locally ad-hoc signed; public binary distribution needs a separate signing/notarization process.

Native state is stored in `~/Library/Application Support/gpuaxle/`. The packaged smoke test uses isolated data, runs a real Metal prediction and writes a report and screenshot:

```sh
release/gpuaxle.app/Contents/MacOS/gpuaxle \
  --smoke-test "$PWD/.local/native-smoke"
```

## Windows 11 x64

Install Python 3.11 x64, Node, the Edge WebView2 Evergreen runtime, an NVIDIA driver and the CUDA 12.x toolkit. A C++ compiler/CMake is needed if a compatible llama-cpp-python wheel is unavailable.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
.\.venv\Scripts\python.exe scripts\download_demo.py
.\.venv\Scripts\python.exe -m gpuaxle.desktop
```

To build a folder containing `gpuaxle.exe`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.\.venv\Scripts\python.exe scripts\build_desktop.py --with-demo
.\release\gpuaxle-windows\gpuaxle.exe
```

Keep the entire output folder. CUDA and WebView2 remain system requirements. State lives in `%LOCALAPPDATA%\gpuaxle`.

## Linux x64 (Ubuntu 24.04)

Install an NVIDIA driver and the CUDA 12.x toolkit. Use the distro's Python 3.12 and GTK/WebKit bindings:

```sh
sudo apt install python3-venv python3-dev build-essential cmake \
  python3-gi python3-gi-cairo gir1.2-gtk-3.0 gir1.2-webkit2-4.1
bash scripts/setup_linux.sh
.venv/bin/python scripts/download_demo.py
.venv/bin/python -m gpuaxle.desktop
```

The virtual environment uses `--system-site-packages` to access GI. The host selects GTK/WebKit, not Qt. State lives in `$XDG_DATA_HOME/gpuaxle`, normally `~/.local/share/gpuaxle`.

To create a source application folder with a desktop launcher:

```sh
.venv/bin/python scripts/build_desktop.py --with-demo
cd release/gpuaxle-linux
./setup.sh
./gpuaxle.sh
```

The folder uses system Python/GTK/WebKit; it is not an AppImage. Its generated desktop entry contains an absolute path, so regenerate it if the folder moves. From the repository, install it in the applications menu with:

```sh
install -Dm755 release/gpuaxle-linux/gpuaxle.desktop \
  "$HOME/.local/share/applications/gpuaxle.desktop"
```

## GPU and browser execution

Windows/Linux results should identify **Spreadsheet · CuPy CUDA**. The CuPy wheel requires a working CUDA toolkit and driver; AMD/Intel GPU backends are not implemented. Setup uses CPU llama.cpp wheels for tokenization/reference; CuPy independently executes the spreadsheet on the GPU. GPU memory must fit expanded weights and activations.

Browser mode serves the built UI from the Python server:

```sh
npm run build
.venv/bin/python -m gpuaxle.server --model /path/to/model.gguf
```

Open http://127.0.0.1:8765. Add `--cpu` for the explicit CPU fallback. See [validation](docs/validation.md) for numerical tests.

The Windows/Linux host has a native-window smoke test:

```sh
.venv/bin/python -m gpuaxle.desktop --cpu \
  --data-dir .local/smoke-data --smoke-test .local/native-smoke
```

On Windows, use `.venv\Scripts\python.exe` and PowerShell syntax. Smoke tests expect the downloaded demo and write `report.json` before exiting.

## License resources

Keep generated `Licenses/` folders with any distributed bundle. The packagers copy installed package notices, model attribution, preferred source for MPL components, and a dependency inventory. Run `scripts/audit_licenses.py` in each target build environment; review additional native libraries collected by that build.

When macOS Python includes LGPL libintl, the packager includes its exact SHA-verified source archive and Homebrew recipe. The library remains dynamically replaceable. After replacing a native library in a local app, re-sign it with `codesign --force --deep --sign - release/gpuaxle.app`. The application's source and build scripts permit rebuilding the bundle. CUDA toolkit DLLs are excluded from the Windows output; Linux uses the distro's shared libraries. See [third-party notices](THIRD_PARTY_NOTICES.md).
