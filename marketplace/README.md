# pogoro.python

Run Python functions as Pogoro jobs from your own code. This installs the `pogoro` package from PyPI, pinned by version and hash.

## Install

    pgr tool install pogoro.python --accept-permissions

## Usage

    from pogoro import toolkit
    from pogoro.remote import configure, remote

    configure(toolkit.client())  # the server and token the CLI gives the tool

Outside a tool, `configure(pogoro.Client())` reads `PGR_API_KEY` (or your
`pgr login`).

    @remote(cpu=2)
    def square(x):
        return x * x

    square(7)        # runs as a Pogoro job, returns 49
    square.local(7)  # runs on your machine

## Permissions

`jobs:write`: to submit your functions as jobs and read back their results.

## Data and network

Your function code and arguments run on third-party hosts. The SDK talks only to your Pogoro server and to the storage URLs it hands out, follows no redirects with your token, and has no telemetry. A `Client` cannot be pickled into a job. See [SECURITY.md](https://github.com/Pogoro-dev-1/pogoro-sdk-python/blob/main/SECURITY.md).
