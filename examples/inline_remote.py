"""Run a Python function as a Pogoro job; run with a local API URL argument."""
import sys
from pogoro import Client
from pogoro.remote import configure, remote

if len(sys.argv) != 2:
    raise SystemExit("usage: inline_remote.py http://127.0.0.1:PORT")
configure(Client(sys.argv[1]))  # the key comes from PGR_API_KEY


@remote(job_class="cpu.m")
def greet(word):
    return word.lower()


print(greet("HELLO"))
