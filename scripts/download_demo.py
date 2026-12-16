"""Download the Apache-2.0 demo; verify bytes before replacing a local file."""
import hashlib
from pathlib import Path
import urllib.request

NAME = 'SmolLM2-135M-Instruct-Q4_K_M.gguf'
URL = f'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816ac/{NAME}'
SHA256 = '2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d'


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024*1024), b''):
            result.update(chunk)
    return result.hexdigest()


def main():
    destination = Path(__file__).resolve().parent.parent/'.local'/'models'/NAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and digest(destination) == SHA256:
        print(f'Already verified: {destination}')
        return
    print('Downloading ~105 MB. Model license: Apache-2.0.')
    print('Model card: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct')
    temporary = destination.with_suffix('.part')
    try:
        with urllib.request.urlopen(URL, timeout=120) as response, temporary.open('wb') as file:
            while chunk := response.read(1024*1024):
                file.write(chunk)
        if digest(temporary) != SHA256:
            raise RuntimeError('SHA-256 mismatch; refusing to use this download.')
        temporary.replace(destination)
        print(f'Verified: {destination}')
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
