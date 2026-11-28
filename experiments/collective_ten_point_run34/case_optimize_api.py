"""Standalone authenticated case-optimization job API; run with one Uvicorn worker."""
import hmac
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / 'outputs/scenic_ten_point_four_train_six_final_deepseek_v4_pro_20261027_run34'
JOBS = Path(os.environ.get('CASE_OPTIMIZE_JOBS', str(ROOT / 'outputs/case_optimize_api_jobs'))).resolve()
SOURCE = Path(os.environ.get('CASE_OPTIMIZE_SOURCE', str(DEFAULT_SOURCE))).resolve()
app = FastAPI(title='案例级提示优化 API')
pool = ThreadPoolExecutor(max_workers=2)
lock = threading.Lock()


class Context(BaseModel):
    text: str = Field(min_length=1, max_length=100000)
    doc_title: str = Field(default='', max_length=1000)
    chunk_id: str = Field(default='', max_length=1000)


class CaseRequest(BaseModel):
    question: str = Field(min_length=1, max_length=12000)
    reference_answer: str = Field(min_length=1, max_length=30000)
    contexts: list[Context] = Field(min_length=5, max_length=5)
    mode: str = Field(default='adaptive', pattern='^(adaptive|fixed)$')
    iterations: int | None = Field(default=None, ge=0, le=10, strict=True)
    max_rounds: int | None = Field(default=None, ge=1, le=100, strict=True)
    initial_prompt: str | None = Field(default=None, min_length=1, max_length=12000)
    prompt: str | None = Field(default=None, min_length=1, max_length=12000)

    @model_validator(mode='after')
    def check_options(self):
        if self.prompt is not None and self.initial_prompt is not None:
            raise ValueError('initial_prompt 和 prompt 不能同时提供')
        if self.mode == 'fixed' and self.iterations is None:
            raise ValueError('fixed 模式需要 iterations')
        if self.mode == 'adaptive' and self.iterations is not None:
            raise ValueError('adaptive 模式不能设置 iterations，应使用 max_rounds')
        if self.mode == 'fixed' and self.max_rounds is not None:
            raise ValueError('fixed 模式不能设置 max_rounds')
        return self


def authenticate(authorization):
    token = os.environ.get('RAG_API_TOKEN', '')
    if not token:
        raise HTTPException(503, '服务未配置 RAG_API_TOKEN')
    if not authorization or not authorization.startswith('Bearer ') or not hmac.compare_digest(authorization[7:], token):
        raise HTTPException(401, '无效的访问令牌', headers={'WWW-Authenticate': 'Bearer'})


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def execute(job_id):
    directory = JOBS / job_id
    save(directory / 'status.json', {'job_id': job_id, 'status': 'running'})
    try:
        env = dict(os.environ, RESTORED_RUN=str(directory), PYTHONIOENCODING='utf-8')
        with (directory / 'worker.log').open('w', encoding='utf-8') as log:
            result = subprocess.run([sys.executable, str(Path(__file__).with_name('case_optimize_worker.py')), str(directory), str(SOURCE)], env=env, stdout=log, stderr=subprocess.STDOUT, timeout=7200)
        if result.returncode != 0:
            raise RuntimeError('案例优化未完成，请检查服务日志')
        save(directory / 'status.json', {'job_id': job_id, 'status': 'completed'})
    except Exception:
        save(directory / 'status.json', {'job_id': job_id, 'status': 'failed', 'error': '案例优化失败，请联系服务管理员检查日志'})


@app.post('/api/v1/prompt/case-optimize/jobs', status_code=202)
def create_job(request: CaseRequest, authorization: str | None = Header(default=None)):
    authenticate(authorization)
    initial = request.initial_prompt if request.initial_prompt is not None else request.prompt
    if not request.question.strip() or not request.reference_answer.strip() or any(not c.text.strip() for c in request.contexts) or initial is not None and not initial.strip():
        raise HTTPException(422, '问题、参考答案、上下文和提供的提示均不能为空白')
    if initial is not None:
        from knowledge_fallback_workflow import validate_qa
        try:
            validate_qa(initial)
        except ValueError as exc:
            raise HTTPException(422, '初始提示不符合现有工作流要求：' + str(exc)) from exc
    required = [SOURCE / 'code_snapshot/config.json'] + [SOURCE / 'stages' / (x + '.json') for x in ('qa', 'evaluation', 'update')]
    if any(not p.is_file() for p in required):
        raise HTTPException(503, '案例优化配置或阶段提示不存在')
    job_id = uuid.uuid4().hex
    with lock:
        directory = JOBS / job_id
        directory.mkdir(parents=True, exist_ok=False)
        save(directory / 'request.json', request.model_dump())
        save(directory / 'status.json', {'job_id': job_id, 'status': 'queued'})
        pool.submit(execute, job_id)
    return {'job_id': job_id, 'status': 'queued'}


@app.get('/api/v1/prompt/case-optimize/jobs/{job_id}')
def get_job(job_id: str, authorization: str | None = Header(default=None)):
    authenticate(authorization)
    if len(job_id) != 32 or any(c not in '0123456789abcdef' for c in job_id):
        raise HTTPException(404, '任务不存在')
    directory = JOBS / job_id
    if not (directory / 'status.json').is_file():
        raise HTTPException(404, '任务不存在')
    status = json.loads((directory / 'status.json').read_text(encoding='utf-8'))
    if status['status'] == 'completed':
        status['result'] = json.loads((directory / 'result.json').read_text(encoding='utf-8'))
    return status
