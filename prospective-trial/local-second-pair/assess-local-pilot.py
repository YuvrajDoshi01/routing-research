import json, os, pathlib, subprocess, sys, time
root=pathlib.Path.cwd()
out=pathlib.Path(__file__).resolve().parent
source=out.parent
sys.path.insert(0,str(root/'prospective-trial'))
from local_endpoint import file_digest, save_once
deadline=time.monotonic()+1800
while not (out/'collection-summary.json').exists():
    if time.monotonic()>deadline:
        raise TimeoutError('Local paired collection did not complete within the analysis wait window')
    time.sleep(5)
plan0=json.loads((out/'collection-plan.json').read_bytes())
roles=('reference','alternate')
artifact_files={'ranker':'ranker.json','grader':'grader.py','runner':'run-local-pair.py',
                'sampling':'sampling.json','development_grades':'development-grades.json','pilot_grades':'pilot-grades.json'}
plan={'schema_version':2,'trial_id':'mmlu-pro-local-second-pair',
      'endpoint_versions':{r: plan0['model_artifacts'][r]['version'] for r in roles},
      'endpoint_sha256':{r: plan0['model_artifacts'][r]['sha256'] for r in roles},
      'grader_version':plan0['grader'],'artifacts':{
          name:{'path':f,'sha256':file_digest(out/f)} for name,f in artifact_files.items()}}
save_once(out/'development-fit-plan.json',plan)
eval_pool=source/'screened-evaluation-pool.csv'
splits=['--split','development='+str(source/'development.csv'),'--split','pilot='+str(source/'pilot.csv'),
        '--split','evaluation='+str(eval_pool)]
subprocess.run([sys.executable,'-B','prospective-trial/split_audit.py','score-pilot',
                str(out/'development-fit-plan.json'),str(out/'pilot-scores.csv'),*splits],check=True)
settings=json.loads((out/'sampling.json').read_bytes())
with (out/'pilot-report.json').open('xb') as report:
    subprocess.run([sys.executable,'-B','prospective-trial/pilot_sizing.py','--pilot-scores',str(out/'pilot-scores.csv'),
                    '--pilot-grades',str(out/'pilot-grades.json'),'--development',str(source/'development.csv'),
                    '--evaluation',str(eval_pool),'--score-column','incumbent_score','--score-direction','lower',
                    '--sizes',*map(str,settings['candidate_sizes_per_task']),'--quota',settings['primary_fraction'],
                    '--seed',str(settings['bootstrap_seed'])],check=True,stdout=report)
print('Pilot report generated from pinned paired receipts. No evaluation prompts were sent.')
