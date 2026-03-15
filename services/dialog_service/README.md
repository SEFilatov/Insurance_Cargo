# Dialog Service MVP (AI Agent Tester)

## Целевая архитектура

- **Frontend (React + Vite + TS)**: чат-интерфейс тестировщика, метаданные сессии, feedback, toast, transport chips.
- **Backend (FastAPI)**: REST API, orchestration вызова Yandex AI Studio, логирование событий, export transcript.
- **Storage layer**:
  - SQLite для local dev (реализовано);
  - YDB adapter boundary (под production wiring).
- **Integration layer**:
  - `integrations/agent_client.py` — клиент к AI Studio;
  - `integrations/tariff_engine_client.py` — future-ready client abstraction;
  - `integrations/object_storage_client.py` — выгрузка transcript в Object Storage.
- **Deployment layer**: Dockerfile, docker-compose, GitHub Actions, API Gateway spec.

## Структура проекта

```text
services/dialog_service/
  backend/
    app/
      api/routes.py
      core/{config.py,logging.py}
      integrations/{agent_client.py,tariff_engine_client.py,object_storage_client.py}
      services/chat_service.py
      storage/{base.py,factory.py,models.py,sqlite_storage.py,ydb_storage.py}
      schemas/api.py
      deps.py
      main.py
  frontend/
    src/
      components/{SessionStartForm,ChatMessage,ChatComposer,FeedbackBar,TransportChips,Toast}.tsx
      lib/api.ts
      styles/theme.css
      App.tsx
      main.tsx
    index.html
  deploy/api-gateway.example.yaml
  Dockerfile
  docker-compose.yml
  .env.example
```

## API Endpoints
- `POST /api/session/start`
- `POST /api/chat/send`
- `POST /api/message/feedback`
- `POST /api/session/close`
- `GET /api/session/{session_id}`
- `GET /api/admin/sessions`
- `GET /api/admin/session/{session_id}/export`
- `GET /api/health`

## Локальный запуск

```bash
cp .env.example .env
docker compose up --build
```

Health:

```bash
curl http://localhost:8080/api/health
```

## GitHub Actions deploy
Workflow: `.github/workflows/dialog_service_mvp_deploy.yml`

## yc CLI пример

```bash
yc serverless container revision deploy \
  --container-id "$YC_SERVERLESS_CONTAINER_ID" \
  --image "cr.yandex/$YC_REGISTRY_ID/$IMAGE_NAME:$GITHUB_SHA" \
  --cores 1 --memory 512Mb --concurrency 16 \
  --environment APP_ENV=$APP_ENV,APP_NAME=$APP_NAME,LOG_LEVEL=$LOG_LEVEL
```
