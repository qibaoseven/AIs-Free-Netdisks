import os
import socket
import subprocess
import time

print("START", time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), flush=True)
print("hostname:", socket.gethostname(), flush=True)
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
rc = subprocess.run(["nvidia-smi"], check=False).returncode
print("nvidia-smi exit:", rc, flush=True)
print("END", time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), flush=True)
