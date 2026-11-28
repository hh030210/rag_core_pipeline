"""Run one case in a separate process to isolate existing runtime globals."""
import json
import os
from pathlib import Path
import sys

job = Path(sys.argv[1]).resolve()
source = Path(sys.argv[2]).resolve()
assert Path(os.environ['RESTORED_RUN']).resolve() == job
import ten_point_workflow as workflow
runtime = workflow.bind()
req = json.loads((job / 'request.json').read_text(encoding='utf-8'))
cfg = json.loads((source / 'code_snapshot/config.json').read_text(encoding='utf-8'))
cfg.update(workers=1)
if req['mode'] == 'fixed':
    cfg['case_iterations'] = req['iterations']
else:
    cfg.pop('case_iterations', None)
    if req.get('max_rounds') is not None: cfg['max_rounds'] = req['max_rounds']
if os.environ.get('CASE_OPTIMIZE_MODEL'):
    cfg['model'] = os.environ['CASE_OPTIMIZE_MODEL']
if os.environ.get('CASE_OPTIMIZE_BASE_URL'):
    cfg['base_url'] = os.environ['CASE_OPTIMIZE_BASE_URL'].rstrip('/')
stages = {name: json.loads((source / 'stages' / (name + '.json')).read_text(encoding='utf-8')) for name in ('qa', 'evaluation', 'update')}
for item in stages.values():
    if runtime.digest(item['text']) != item['sha256']:
        raise ValueError('Stored stage prompt hash mismatch')
initial = req.get('initial_prompt') if req.get('initial_prompt') is not None else req.get('prompt')
if initial is not None:
    text = workflow.k.validate_qa(initial)
    stages['qa'] = {'text': text, 'sha256': runtime.digest(text)}
row = {'id': 'case', 'question': req['question'], 'reference_answer': req['reference_answer'], 'context_documents': req['contexts']}
state = runtime.train_one(runtime.API(cfg), stages, cfg, row)
if state['status'] != 'complete' or req['mode'] == 'fixed' and state['selected_iteration'] != req['iterations']:
    raise RuntimeError('Requested fixed update count not completed')
result = {'optimized_prompt': state['prompt'], 'selected_iteration': state['selected_iteration'], 'evaluated_update_rounds': len(state['history']) - 1, 'mode': req['mode'], 'initial_prompt_source': 'user' if initial is not None else 'configured', 'initial_prompt_sha256': stages['qa']['sha256'], 'stop_reason': state['stop_reason'], 'history': state['history'], 'model': cfg['model']}
runtime.save(job / 'result.json', result)
