"""Small, deterministic SDK example; run with a local API URL argument."""
import sys
from pogoro import Client

if len(sys.argv) != 2:
    raise SystemExit("usage: job_flow.py http://127.0.0.1:PORT")
client = Client(sys.argv[1])  # the key comes from PGR_API_KEY
job = client.run("echo hello", job_class="cpu.m")
print(job.id)
for chunk in client.logs(job.id):
    print(chunk.text, end="")
