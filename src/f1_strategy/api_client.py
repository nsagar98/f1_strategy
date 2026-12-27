import time
import logging
import requests
import pandas as pd

from .config import (
    BASE_URL,
    REQUEST_TIMEOUT,
    REQUEST_DELAY,
    MAX_RETRIES
)

logger = logging.getLogger(__name__)


class OpenF1Client:

    def __init__(self):
        self.session = requests.Session()

    def fetch(self, endpoint, params=None):

        url = f"{BASE_URL}/{endpoint}"

        for attempt in range(MAX_RETRIES):

            time.sleep(REQUEST_DELAY)

            try:
                response = self.session.get(
                    url,
                    params=params,
                    timeout=REQUEST_TIMEOUT
                )

                response.raise_for_status()

                return pd.DataFrame(response.json())

            except requests.HTTPError as error:

                status = error.response.status_code

                if status != 429 and status < 500:
                    raise

                if attempt == MAX_RETRIES - 1:
                    raise

                wait_time = 2 ** (attempt + 1)

                logger.warning(
                    "HTTP %s. Retrying in %s seconds",
                    status,
                    wait_time
                )

                time.sleep(wait_time)

            except (
                requests.ConnectionError,
                requests.Timeout
            ):

                if attempt == MAX_RETRIES - 1:
                    raise

                wait_time = 2 ** (attempt + 1)

                logger.warning(
                    "Connection failed. Retrying in %s seconds",
                    wait_time
                )

                time.sleep(wait_time)