"""Inventory installed Python notices and every locked npm package, offline.

Run after setup on each target. This inventories evidence; it does not infer a
complete binary's legal obligations solely from a package's top-level license.
"""
import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import sys

ROOT=Path(__file__).resolve().parent.parent


def inventory():
    python=[]
    missing=[]
    for distribution in sorted(metadata.distributions(),key=lambda d:d.metadata['Name'].lower()):
        if sys.prefix != sys.base_prefix and not Path(distribution.locate_file('')).resolve().is_relative_to(Path(sys.prefix).resolve()):
            continue  # Linux system GTK packages are used, not redistributed.
        name=distribution.metadata['Name']
        notices=[]
        for entry in distribution.files or []:
            if not any(part.lower().startswith(('license','licence','copying','notice','authors')) for part in entry.parts):
                continue
            file=Path(distribution.locate_file(entry))
            if file.is_file():
                notices.append({'path':str(entry),'sha256':hashlib.sha256(file.read_bytes()).hexdigest()})
        if not notices and name.lower().replace('_','-') == 'proxy-tools' and distribution.version == '0.1.0':
            # Upstream sdist omits its license and labels it MIT in metadata;
            # the actual upstream notice is BSD and is preserved separately.
            file=ROOT/'native/licenses/proxy_tools-LICENSE.txt'
            if file.is_file():
                notices.append({'path':'native/licenses/proxy_tools-LICENSE.txt',
                                'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
                                'provenance':'https://github.com/jtushman/proxy_tools/blob/ccd35a569b95bec271a59890780c7821756c548a/LICENSE.txt'})
        if not notices:
            missing.append(name)
        python.append({'name':name,'version':distribution.version,
                       'license_expression':distribution.metadata.get('License-Expression'),
                       'license_classifiers':[v for v in distribution.metadata.get_all('Classifier',[]) if v.startswith('License ::')],
                       'notices':notices})
    npm=[]
    lock=json.loads((ROOT/'package-lock.json').read_text())
    for path,entry in sorted(lock['packages'].items()):
        if not path:continue
        license=entry.get('license')
        if not license or license not in ('MIT','Apache-2.0','ISC','BSD-3-Clause'):
            missing.append(path+': license needs review ('+str(license)+')')
        npm.append({'path':path,'version':entry['version'],'license':license,'development':entry.get('dev',False)})
    if missing:
        raise ValueError('License evidence needs review: '+', '.join(missing))
    return {'schema':1,'scope':'Installed Python environment (including build tools) and complete npm lockfile. Binary/system/model obligations are documented in THIRD_PARTY_NOTICES.md.',
            'platform':platform.system()+' '+platform.machine(),'python':python,'npm':npm}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=inventory()
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(f'License evidence present: {len(result["python"])} Python distributions; {len(result["npm"])} locked npm packages.')


if __name__=='__main__':main()
