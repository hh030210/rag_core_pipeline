import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from fastapi import HTTPException
from pydantic import ValidationError
import case_optimize_api as api


class JobApiTest(unittest.TestCase):
    def test_auth_validation_and_job_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);source=path/'source';(source/'stages').mkdir(parents=True);(source/'code_snapshot').mkdir()
            (source/'code_snapshot/config.json').write_text('{}')
            for name in ('qa','evaluation','update'):(source/'stages'/f'{name}.json').write_text('{}')
            with patch.dict(os.environ,{'RAG_API_TOKEN':'example-test-token'}), patch.object(api,'JOBS',path/'jobs'), patch.object(api,'SOURCE',source), patch.object(api.pool,'submit') as submit:
                payload={'question':'问题','reference_answer':'参考','contexts':[{'text':'文档'}]*5,'mode':'fixed','iterations':3}
                with self.assertRaises(HTTPException):api.create_job(api.CaseRequest(**payload),None)
                with self.assertRaises(ValidationError):api.CaseRequest(**{**payload,'contexts':[]})
                with self.assertRaises(ValidationError):api.CaseRequest(**{**payload,'mode':'adaptive'})
                self.assertEqual(api.CaseRequest(**{k:v for k,v in payload.items() if k not in ('mode','iterations')}).mode,'adaptive')
                with self.assertRaises(ValidationError):api.CaseRequest(**{**payload,'prompt':'x','initial_prompt':'y'})
                authorization='Bearer example-test-token'
                response=api.create_job(api.CaseRequest(**payload),authorization)
                job=response['job_id'];submit.assert_called_once()
                self.assertEqual(api.get_job(job,authorization)['status'],'queued')
                with self.assertRaises(HTTPException):api.get_job('f'*32,authorization)
                self.assertEqual(json.loads((path/'jobs'/job/'request.json').read_text(encoding='utf8'))['iterations'],3)


if __name__=='__main__':unittest.main()
