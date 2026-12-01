#!/usr/bin/env python3
"""Export a dated, verifiable SDE reading snapshot; never executes research code."""
from pathlib import Path
import argparse, hashlib, json, math, re
ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/'project/runs/alignment_error_diagnostic_20261120'
DEST = ROOT/'docs/gemini_20261201'
AUDIT = ROOT/'project/runs/probability_audit_20261201'
BRIEF = ROOT/'docs/GEMINI_SDE_WRITING_BRIEF_20261201_CN.md'
WEB_BRIEF = ROOT/'docs/GEMINI_WEB_REVISION_20261201_CN.md'
def sha(b): return hashlib.sha256(b).hexdigest()
def rel(p): return p.relative_to(ROOT).as_posix()
def groups():
    papers = [BRIEF, WEB_BRIEF, ROOT/'docs/GEMINI_READING_INDEX_20261201_CN.md', ROOT/'manuscripts/english_first_20261201/README_CN.md', ROOT/'manuscripts/review_20261201/README_CN.md', ROOT/'manuscripts/ONLINE_SYNC_20261201.json']
    supplement = [AUDIT/'PLAN_CN.md', AUDIT/'RESULTS_CN.md', AUDIT/'SAMPLING_SUMMARY.json', AUDIT/'MC_DROPOUT_SUMMARY.json', AUDIT/'VERIFICATION.json']
    papers += [AUDIT/'RESULTS_CN.md']
    papers += sorted((ROOT/'manuscripts').glob('wpf_*/main.tex'))
    papers += sorted((ROOT/'manuscripts/review_20261201').glob('wpf_*/main.tex'))
    papers += [ROOT/'manuscripts/review_20261201/wpf_powerspace_sde_en/refs.bib']
    papers += sorted(RUN.glob('*.md'))
    code = sorted(p for p in (RUN/'code').iterdir() if p.suffix in {'.py','.sh','.txt'} and p.is_file())
    code += sorted(AUDIT.glob('*.py'))
    results = sorted(AUDIT.glob('*SUMMARY.json')) + sorted((RUN/'output').glob('*.json')) + sorted((RUN/'output_summary').glob('*.json'))
    web = [WEB_BRIEF, ROOT/'manuscripts/wpf_powerspace_sde_en/main.tex', ROOT/'manuscripts/wpf_powerspace_sde_en/refs.bib', RUN/'output_summary/pool20.json', RUN/'output_summary/pool20c.json']
    return {'01_paper_and_evidence.txt':papers, '02_source_code.txt':code, '03_aggregate_results.txt':results, '04_WEB_ENGLISH_EDITING_PACKET.txt':web + supplement, '06_PROBABILITY_BASELINE_AUDIT.txt':supplement}
def record(p):
    b=p.read_bytes(); b.decode('utf-8')
    d={'path':rel(p),'bytes':len(b),'sha256':sha(b)}
    if p.suffix=='.json':
        constants=[]
        json.loads(b,parse_constant=lambda x:constants.append(x))
        if constants:d['nonstandard_json_constants']=sorted(set(constants))
    return d

def bundle(paths):
    chunks=[b'SDE research snapshot 2026-12-01. Both USTC online manuscripts have been synchronized and compiled; see manuscripts/ONLINE_SYNC_20261201.json.\n']
    for p in paths:
        b=p.read_bytes();r=record(p)
        chunks.append(('\n===== BEGIN FILE '+r['path']+' =====\nSHA256: '+r['sha256']+'\nBYTES: '+str(len(b))+'\n\n').encode()+b+b'\n===== END FILE =====\n')
    return b''.join(chunks)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--check-only',action='store_true');args=ap.parse_args()
    gs=groups();obj={'date':'2026-12-01','status':'snapshot; both USTC online manuscripts synchronized and compiled','attachments':{},'bundles':{},'files':[]}
    for name,source in [('00_GEMINI_SDE_WRITING_BRIEF_CN.txt',BRIEF),('05_ENGLISH_MAIN.txt',ROOT/'manuscripts/wpf_powerspace_sde_en/main.tex')]:
        b=source.read_bytes()
        obj['attachments'][name]={'bytes':len(b),'sha256':sha(b),'source':record(source)}
        if args.check_only:assert (DEST/name).read_bytes()==b,'Stale attachment: '+name
        else:DEST.mkdir(parents=True,exist_ok=True);(DEST/name).write_bytes(b)
    for name,paths in gs.items():
        b=bundle(paths);obj['bundles'][name]={'bytes':len(b),'sha256':sha(b),'source_count':len(paths)}
        obj['files'].extend(record(p) for p in paths)
        if args.check_only: assert (DEST/name).read_bytes()==b, 'Stale bundle: '+name
        else:DEST.mkdir(parents=True,exist_ok=True);(DEST/name).write_bytes(b)
    manifest=json.dumps(obj,ensure_ascii=False,indent=2)+'\n'
    if args.check_only:assert (DEST/'manifest.json').read_text()==manifest,'Stale manifest'
    else:(DEST/'manifest.json').write_text(manifest)
    # Current entry local links must resolve in both full and compact trees.
    for entry in [ROOT/'docs/GEMINI_READING_INDEX_20261201_CN.md', BRIEF, WEB_BRIEF]:
        for target in re.findall(r'\]\(([^)]+)\)',entry.read_text()):
            if not target.startswith(('http:', 'https:', '#')):
                assert (entry.parent/target.split('#')[0]).exists(), 'Missing entry target: '+target
    print(json.dumps({'sources':len(obj['files']),'bundle_bytes':sum(x['bytes'] for x in obj['bundles'].values()),'verified':args.check_only}))
if __name__=='__main__':main()
