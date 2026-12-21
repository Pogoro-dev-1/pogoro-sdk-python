# Security

## Reporting a vulnerability

Email **support@pogoro.net** with:

- the issue
- the SDK version
- the steps to reproduce it

Please do not open a public issue for a vulnerability. Our policy, including
safe harbour for good-faith research, is at
<https://pogoro.net/legal/security>.

**In scope:** this SDK (the `pogoro` package on PyPI and this repository).
Report issues in the Pogoro service itself the same way.

## What the SDK trusts

- **The coordinator** (the server you name in `Client`, by default
  `https://pogoro.net`) is trusted. It sees your jobs and their inputs, and it
  hands out the storage URLs, the relay list and each job's host key.
- **Hosts** (the machines that run your jobs) are not trusted with your
  machine. A host sees the code, arguments, inputs and secrets of the jobs it
  runs, and it writes their outputs. Treat anything a host returns as
  untrusted data:
  - Results of remote functions are JSON by default.
  - `result="pickle"` needs `trust_hosts=True`, because unpickling host
    output gives that host code execution on your machine. The HMAC on a
    pickled result only rules out tampering in storage or transit, since the
    job (and so the host) can read its key.
- **Relays** are not trusted. Relayed inputs are end-to-end encrypted to the
  host's key (Noise KK, then AES-256-GCM) over TLS 1.3 pinned to each relay's
  key. A relay, or anything between you and the host, sees only ciphertext.
  - The coordinator names the relays, signs the relay list and gives out the
    host's key (`peer_key`), so this protects against relays and the network,
    not against the coordinator.
  - The relay list's signature adds trust only when you pin its keys with
    `PGR_RELAY_TICKET_PUBLIC_KEYS`. Without that, it is checked with keys the
    coordinator itself names.
- **Storage** is reached through presigned URLs from the coordinator:
  - They must be https (unless you pass `allow_insecure=True`, or the address
    is loopback).
  - They never get your API key.
  - Their redirects are refused.

## GPU package artifacts

A GPU job that needs Python packages first runs a setup job. The setup job
installs the packages and stores them as `pgr-pkgs-<hash>` artifacts in your
project. Every later GPU job with the same packages unpacks those artifacts
instead of installing again.

The host that ran the setup job built those artifacts. It also reported their
digest and size, so checking them against what the API lists proves nothing
about that host's honesty, and the SDK does not claim to. A dishonest setup
host could plant code that later GPU jobs with those packages run. That code
runs on hosts, not on your machine, unless you take pickled results with
`trust_hosts=True`.

If this matters for your work:

- use your own image with the packages already installed (`image=`), or
- use a project of its own, so jobs there never reuse packages built for
  other work.

## Your API key

- `Client()` reads the key from the `token` argument, `PGR_API_KEY`,
  `PGR_TOKEN`, or the CLI's saved sign-in. It uses the saved sign-in only for
  the server that sign-in belongs to.
- The key goes only to the coordinator:
  - Plain `http://` is refused except to a loopback address, unless you pass
    `allow_insecure=True`.
  - API requests never follow redirects (`redirect_refused`).
  - The `Authorization` header is never copied onto another request.
- `repr(client)` never shows the key.
- A `Client` (or `AsyncClient`) cannot be pickled. Shipping one to a job, in a
  closure or as an argument of a remote function, raises `TypeError` instead
  of giving your key to the host. A job that needs the API should make its own
  `pogoro.Client()` with a key from a project secret.
- Never pass secrets as arguments of a remote function: arguments travel to
  the host as data. Use project secrets.
- Keep keys out of source code and logs. The examples read `PGR_API_KEY`.

## Supported versions

Security fixes go into the latest release. Upgrade with
`pip install -U pogoro`.
