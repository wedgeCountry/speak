
import logging

from .config import get_settings

_settings = get_settings()

DEFAULT_HOST = _settings.host
DEFAULT_PORT = _settings.port
DEFAULT_BASE_URL = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"

# LOG_LEVEL from the environment/.env must also drive the application logger
# ("speak"); uvicorn's log_level only configures the uvicorn.* loggers.
logging.basicConfig(
    level=_settings.log_level.upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("speak").setLevel(_settings.log_level.upper())