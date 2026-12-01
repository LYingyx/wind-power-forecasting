"""Call the configured image skill without modifying any model or training code."""
from pathlib import Path
import subprocess, sys
HERE=Path(__file__).resolve().parent
name=sys.argv[1]
assert name in ['main','details']
reference=HERE.parent/'framework_hfull_layout_v20_20261117/style_fragments.png'
args=['bash','/home/liying/.codex/skills/codexzh-image/scripts/openai-image.sh',
      'edit','--model','gpt-image-2.6-sunburst','--image',str(reference),
      '--prompt',(HERE/f'prompt_{name}.txt').read_text(),
      '--size','1536x1024','--quality','high','--out',str(HERE/f'{name}_draft.png')]
with (HERE/f'{name}_generation.log').open('w') as log:
    result=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT)
print(name, 'exit code', result.returncode)
if result.returncode:
    print((HERE/f'{name}_generation.log').read_text()[-2000:])
sys.exit(result.returncode)
