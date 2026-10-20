import subprocess
import sys




try:
    # 1. Start Docker Compose and wait for success
    print("Starting Docker Compose...")
    subprocess.run(["docker", "compose", "up", "-d"], check=True)
    
   

except subprocess.CalledProcessError as e:
    print(f"\n❌ Error: Command failed with exit code {e.returncode}. Exiting program.", file=sys.stderr)
    sys.exit(e.returncode)
