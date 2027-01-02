"""Single verified runtime; importing never loads a model."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parent
LOCK='48aeafc4246dde357fbacf1bce023fc2144e192029904760e1c4ff3ff3c398ba'
def require(ok,why):
    if not ok:raise ValueError(why)
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify():
    path=ROOT/'manifest.json'
    require(sha(path)==LOCK,'manifest changed')
    data=json.loads(path.read_bytes())
    seen={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    require(seen==set(data['files'])|{'manifest.json','__init__.py'},'unexpected or missing asset')
    for name,digest in data['files'].items():
        p=ROOT/name
        require(not p.is_symlink() and p.resolve().is_relative_to(ROOT) and sha(p)==digest,'runtime changed: '+name)
    return data
def verify_host():
    data=verify()
    from reme.twinwake.steno_v3 import pipeline
    host=Path(pipeline.__file__).resolve().parents[3]
    for key,pin in data['host'].items():
        require(sha(host/key)==pin,'incompatible host: '+key)
    return data
def verified_backbone(path):
    spec=verify()['backbone']
    root=Path(path).resolve(strict=True)
    require(spec['name']=='Qwen/Qwen3-Reranker-0.6B' and root.is_dir(),'unexpected backbone')
    expected=spec['files']
    allowed=set(expected)|{'.gitattributes','README.md','modules.json','sentence_bert_config.json','config_sentence_transformers.json'}
    require(all(p.is_file() and p.name in allowed or p.is_dir() and p.name in {'.cache','1_LogitScore','.git'} for p in root.iterdir()),'unexpected backbone file')
    for key,f in expected.items():
        p=root/key
        require(p.is_file() and p.stat().st_size==f['size'],'backbone missing or wrong size: '+key)
    for key,f in expected.items():
        require(sha(root/key)==f['sha256'],'backbone changed: '+key)
    return root
verify()
