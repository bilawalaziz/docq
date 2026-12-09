from celery import Celery

from app.config import settings
from app.core.observability import setup_tracing

setup_tracing()

celery_app = Celery("docq", broker=settings.myredis_url, backend=settings.myredis_url)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
)

celery_app.autodiscover_tasks(["app.services"])
import app.services.processing  # noqa
