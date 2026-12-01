#!/bin/bash
while ! grep -q DATA_COPY_DONE /shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output/proto/swode/copy_v1006001.log; do sleep 30; done
scp -q /shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/code/gpu_queue.py /shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/code/swode.py v1006001:~/wind_proto/code/
ssh v1006001 "cd ~/wind_proto/code && ~/anaconda3/envs/chronos/bin/python -c \"import torch;print(torch.cuda.is_available())\" && setsid nohup ~/anaconda3/envs/chronos/bin/python gpu_queue.py v1 > ~/wind_proto/output/proto/swode/queue_v1.log 2>&1 < /dev/null &"
echo LAUNCHED_V1
