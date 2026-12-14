"""Load configuration from .env (local) or Streamlit secrets (cloud).

On Streamlit Community Cloud there is no .env file; keys are entered in the
"Secrets" UI (TOML). This module copies those secrets into `os.environ` so the
rest of the code keeps using plain `os.getenv`.

Import this module early (it is imported by `llm.py` and `tools.py`) and it
handles both cases automatically.
"""

import os
import sys

from dotenv import load_dotenv

load_dotenv()

# Only reach into st.secrets when Streamlit is already running (app.py imports
# streamlit first). The CLI never imports Streamlit, so this stays a no-op there.
if "streamlit" in sys.modules:
    try:
        import streamlit as st

        for key, value in dict(st.secrets).items():
            if key not in os.environ and isinstance(value, (str, int, float)):
                os.environ[key] = str(value)
    except Exception:
        pass
