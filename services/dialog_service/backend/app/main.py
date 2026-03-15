from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import setup_logging

settings = get_settings()
setup_logging(settings.log_level)

app = FastAPI(title=settings.app_name)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=['*'],
    allow_headers=['*'],
)
app.include_router(router)


def _resolve_frontend_dist() -> Path:
    """Resolve frontend dist path across local and container layouts."""
    current_file = Path(__file__).resolve()
    for base in current_file.parents:
        candidate = base / 'frontend' / 'dist'
        if candidate.exists():
            return candidate

    # Fallback for container runtime layout where backend lives in /app/app.
    return current_file.parent.parent / 'frontend' / 'dist'


frontend_dist = _resolve_frontend_dist()
if frontend_dist.exists():
    app.mount('/assets', StaticFiles(directory=frontend_dist / 'assets'), name='assets')


@app.get('/', include_in_schema=False)
async def index() -> FileResponse | dict[str, str]:
    index_file = frontend_dist / 'index.html'
    if index_file.exists():
        return FileResponse(index_file)
    return {'status': 'frontend_not_built'}
