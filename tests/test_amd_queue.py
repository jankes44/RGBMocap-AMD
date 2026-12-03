from pathlib import Path
from mocap.queue_groups import grouped_jobs,join_single_pipeline

def jobs(project):
 return [(stage,['--project',str(project),'--result','initial']) for stage in ('exmr_preprocess','exmr_features','exmr')]

def test_amd_single_actor_uses_separate_processes(monkeypatch,tmp_path):
 monkeypatch.setenv('RGB_MOCAP_BACKEND','rocm')
 queue=jobs(tmp_path)
 assert join_single_pipeline(queue,tmp_path)==queue
 assert grouped_jobs(queue,tmp_path)==queue

def test_cuda_connected_pipeline_preserved(monkeypatch,tmp_path):
 monkeypatch.delenv('RGB_MOCAP_BACKEND',raising=False)
 for queue in (join_single_pipeline(jobs(tmp_path),tmp_path),grouped_jobs(jobs(tmp_path),tmp_path)):
  assert len(queue)==1 and queue[0][0]=='exmr_batch'
  assert 'all' in queue[0][1]

def test_amd_multiple_actors_keep_per_phase_batching(monkeypatch,tmp_path):
 monkeypatch.setenv('RGB_MOCAP_BACKEND','rocm')
 queue=grouped_jobs(jobs(tmp_path/'a')+jobs(tmp_path/'b'),tmp_path)
 assert [stage for stage,_ in queue]==['exmr_batch']*4
 assert [args[args.index('--batch-phase')+1] for _,args in queue]==['exmr_preprocess','body','hand','exmr']
