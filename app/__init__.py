
from .config import get_settings

_settings = get_settings()

DEFAULT_HOST = _settings.host
DEFAULT_PORT = _settings.port
DEFAULT_BASE_URL = f"https://{DEFAULT_HOST}:{DEFAULT_PORT}"