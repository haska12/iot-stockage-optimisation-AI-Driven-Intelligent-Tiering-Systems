from pathlib import Path
import subprocess
import sys

# Get absolute path to project root (parent of script/ folder)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def start_fastapi():
    try:
        print("Starting FastAPI app locally without Docker...")

        # Run uvicorn as a background process
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "src.serving.api:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "--reload",
            ],
            cwd=PROJECT_ROOT,
        )

        print(f"FastAPI started in background (PID: {process.pid})")
        print("Access endpoint at: http://127.0.0.1:8000")

    except FileNotFoundError:
        print("Error: Python or uvicorn not found.", file=sys.stderr)


if __name__ == "__main__":
    start_fastapi()