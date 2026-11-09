from __future__ import annotations

import random
from datetime import datetime


def make_model_id(architecture: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{architecture}_{stamp}_{random.randint(1, 100)}"
