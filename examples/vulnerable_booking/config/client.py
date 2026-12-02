import logging


logger = logging.getLogger(__name__)


def create_client(api_key: str):
    logger.info("Starting provider with api_key=%s", api_key)
    return {"api_key": api_key}

