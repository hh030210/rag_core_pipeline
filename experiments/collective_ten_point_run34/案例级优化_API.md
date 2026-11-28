# 案例级提示优化接口

本服务独立运行，遵循已有接口的 Bearer 认证风格；并未修改或注册到现有 8010 服务。首次启动前安装 `fastapi`、`uvicorn`，配置 `RAG_API_TOKEN`。默认读取本项目 run34 的 `code_snapshot/config.json` 和已生成的 `stages/{qa,evaluation,update}.json`；也可用 `CASE_OPTIMIZE_SOURCE` 指定相同结构的实验目录。服务复用这些阶段提示，不在每个案例重复生成 Meta-Prompt。上游模型和地址可由 `CASE_OPTIMIZE_MODEL`、`CASE_OPTIMIZE_BASE_URL` 覆盖，上游调用仍使用原有工作流的认证方式。

在 `analysis/evidence_explainer` 目录启动，指定一个服务进程：

```bash
export RAG_API_TOKEN='填写服务访问令牌'
uvicorn case_optimize_api:app --host 127.0.0.1 --port 8011 --workers 1
```

创建任务：

```bash
curl -X POST http://127.0.0.1:8011/api/v1/prompt/case-optimize/jobs \
 -H "Authorization: Bearer $RAG_API_TOKEN" -H 'Content-Type: application/json' \
 -d '{"question":"问题","reference_answer":"参考答案","contexts":[{"text":"片段1"},{"text":"片段2"},{"text":"片段3"},{"text":"片段4"},{"text":"片段5"}],"mode":"fixed","iterations":3}'
```

返回 `202` 和 `job_id`。可选 `initial_prompt` 用作初始QA提示，兼容旧字段 `prompt`，两者不能同时提供；提示必须满足原工作流校验。默认 `mode=adaptive`，可用 `max_rounds` 指定上限；`mode=fixed` 时必须设置 `iterations`（0～10），为初始作答和评价后的更新次数。请求必须包含恰好5条非空上下文，每条可附 `doc_title` 和 `chunk_id`。

查询 `GET /api/v1/prompt/case-optimize/jobs/{job_id}`，使用同一认证头。状态为 `queued`、`running`、`completed`、`failed`；完成后 `result` 包含 `optimized_prompt`、`iterations`、`history`、`model` 和停止原因。每轮结果保存在服务端任务目录，默认 `outputs/case_optimize_api_jobs/`，可用 `CASE_OPTIMIZE_JOBS` 指定。任务数据包含问题、上下文和模型响应，应限制目录访问。服务最多并发执行两个案例，其他排队。

服务进程重启不会自动恢复未完成任务；运行前应检查服务可用性。仅绑定本机，跨主机访问需由部署方配置TLS、鉴权及网络访问控制。当前所有使用同一令牌的调用方共享任务访问权限，不提供租户隔离。
