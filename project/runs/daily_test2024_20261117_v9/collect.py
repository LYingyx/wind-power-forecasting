"""One-shot collection; does not schedule monitoring or change running jobs."""
from pathlib import Path
import concurrent.futures,subprocess,sys

RUN=Path(__file__).resolve().parent
REMOTE='/home/liying/wind_physics_project/project/runs/'+RUN.name+'/'

def collect(host):
    subprocess.run(['rsync','-a','--include=*/','--include=metrics.json','--include=SUCCESS.json',
        '--include=progress.json','--include=FAILURE.json','--exclude=*',host+':'+REMOTE+'jobs/',str(RUN/'jobs')+'/'],check=True)
    subprocess.run(['rsync','-a','--include=queue_*.log','--include=QUEUE_COMPLETE_*.json','--exclude=*',
        host+':'+REMOTE,str(RUN)+'/'],check=True)

if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(2) as ex:list(ex.map(collect,['v1006001','v1006002']))
    subprocess.run([sys.executable,str(RUN/'summarize.py')],check=True)
