import os

# PROJECT_DIR defaults to this file's directory; no hardcoded absolute path.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# WORKSPACE_DIR can be set by env. Fallback is 3 levels above PROJECT_DIR.
WORKSPACE_DIR = os.getenv(
    "WORKSPACE_DIR",
    os.path.abspath(os.path.join(PROJECT_DIR, "..", "..", "..")),
)
