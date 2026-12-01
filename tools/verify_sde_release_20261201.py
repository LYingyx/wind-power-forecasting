#!/usr/bin/env python3
"""Validate release artifacts statically; never executes research modules."""
from pathlib import Path
import argparse, ast, hashlib, json, re, zipfile
ap=argparse.ArgumentParser();ap.add_argument('--release',required=True);ap.add_argument('--source');args=ap.parse_args()
root=Path(args.release).resolve();source=Path(args.source).resolve() if args.source else None
sha=lambda b:hashlib.sha256(b).hexdigest()
errors=[]; warnings=[]
manifest=json.loads((root/'provenance/SOURCE_MAP.json').read_text())
for item in manifest['source_files']:
    if 'transformation' in item:
        if source and sha((source/item['source']).read_bytes())!=item['source_sha256']:errors.append('source changed: '+item['source'])
        continue
    if sha((root/item['published']).read_bytes())!=item['sha256']: errors.append('copy mismatch: '+item['published'])
    if source and sha((source/item['source']).read_bytes())!=item['sha256']:errors.append('source changed: '+item['source'])
bm=json.loads((root/'gemini/MANIFEST.json').read_text())
for name,item in bm['bundles'].items():
    b=(root/'gemini'/name).read_bytes(); t=b.decode()
    if sha(b)!=item['sha256'] or len(b)!=item['bytes']:errors.append('bundle hash: '+name)
    if not t.endswith('===== END BUNDLE '+name+' =====\n'):errors.append('bundle truncated: '+name)
    for f in item['files']:
        raw=(root/f['path']).read_bytes();text=raw.decode()
        block='===== BEGIN FILE '+f['path']+' =====\nSHA256: '+f['sha256']+'\nBYTES: '+str(f['bytes'])+'\n\n'+text+'\n===== END FILE '+f['path']+' ====='
        if block not in t or sha(raw)!=f['sha256']:errors.append('bundle block mismatch: '+f['path'])
allowed={'README.md','.gitignore','docs','manuscripts','code','evidence','figures','gemini','provenance','tools'}
for p in root.iterdir():
    if p.name!='.git' and p.name not in allowed:errors.append('unexpected root path: '+p.name)
files=[p for p in root.rglob('*') if p.is_file() and '.git' not in p.relative_to(root).parts]
json_nonstandard=[]
for p in files:
    rel=p.relative_to(root).as_posix()
    if p.is_symlink():errors.append('symlink: '+rel)
    if p.suffix in {'.npy','.npz','.pt','.pth','.ckpt'} or p.name in {'.env','.olcli.json'}:errors.append('excluded artifact: '+rel)
    if p.stat().st_size>25_000_000:errors.append('oversize: '+rel)
    if p.suffix=='.py':
        try:ast.parse(p.read_text())
        except Exception as e:errors.append('Python syntax: '+rel+' '+str(e))
    if p.suffix=='.json':
        constants=[]
        try:json.loads(p.read_text(),parse_constant=lambda x:constants.append(x))
        except Exception as e:errors.append('JSON parse: '+rel+' '+str(e))
        if constants:json_nonstandard.append({'path':rel,'constants':sorted(set(constants))})
    if p.suffix in {'.md','.txt','.py','.tex','.bib','.json','.csv'}:
        t=p.read_text()
        patterns=[r'gh[pousr]_[A-Za-z0-9]{30,}',r'github_pat_[A-Za-z0-9_]{30,}',r'sk-[A-Za-z0-9_-]{24,}',r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',r'olcli\s+auth\s+--token\s+\S+']
        for pat in patterns:
            if re.search(pat,t):errors.append('possible credential (content suppressed): '+rel)
for p in [root/'README.md',*sorted((root/'docs').glob('*.md'))]:
    for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
        if not link.startswith(('http:','https:','#')) and not (p.parent/link.split('#')[0]).exists():errors.append('broken link: '+str(p)+' -> '+link)
for lang in ('en','zh'):
    d=root/'manuscripts'/lang;t=(d/'main.tex').read_text()
    for image in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',t):
        if not (d/image).exists():errors.append('missing paper image: '+lang+'/'+image)
    keys=set(re.findall(r'@\w+\s*\{\s*([^,]+)',(d/'refs.bib').read_text()))
    used={k.strip() for group in re.findall(r'\\cite(?:\[[^]]*\])?\{([^}]+)\}',t) for k in group.split(',')}
    if used-keys:errors.append('missing citation keys: '+lang+' '+str(sorted(used-keys)))
    if not (d/'main.pdf').read_bytes().startswith(b'%PDF'):errors.append('PDF signature: '+lang)
with zipfile.ZipFile(root/'gemini/GEMINI_SDE_UPLOAD_20261201.zip') as z:
    if z.testzip():errors.append('ZIP CRC failed')
    for name in bm['bundles']:
        if z.read(name)!=(root/'gemini'/name).read_bytes():errors.append('ZIP bundle mismatch: '+name)
    if z.read('framework_v7.png')!=(root/'figures/framework_v7.png').read_bytes():errors.append('ZIP figure mismatch')
out={'status':'pass' if not errors else 'fail','files':len(files),'bytes':sum(p.stat().st_size for p in files),'source_copies':len(manifest['source_files']),'bundles':len(bm['bundles']),'original_sources_unchanged':not any('source changed:' in e for e in errors) if source else None,'checks':['source/copy hashes','complete bundle delimiters and contents','SDE publication allowlist','static Python parsing','JSON parsing','secret-pattern scan','documentation links','LaTeX figure/citation references','PDF signatures','ZIP CRC and copies'],'legacy_nonstandard_json':json_nonstandard,'errors':errors,'warnings':['Static checks only; research scripts were not imported or executed.','Manuscript PDFs were copied from local compiled artifacts; no new compilation or online sync.','Bibliography key existence does not verify bibliographic metadata.']}
(root/'provenance/VERIFICATION.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(out,ensure_ascii=False,indent=2));raise SystemExit(bool(errors))
