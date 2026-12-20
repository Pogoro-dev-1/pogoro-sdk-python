# pogoro.python

Run Python functions as Pogoro jobs from your own code. This installs the `pogoro` package from PyPI, pinned by version and hash.

## Install

    pgr tool install pogoro.python --accept-permissions

## Usage

    from pogoro import Client
    from pogoro.remote import configure, remote

    configure(Client("<server>", "<token>"))

    @remote(cpu=2)
    def square(x):
        return x * x

    square(7)        # runs as a Pogoro job, returns 49
    square.local(7)  # runs on your machine

## Permissions

`jobs:write`: to submit your functions as jobs and read back their results.

## Data and network

Your function code and arguments run on third-party hosts. The SDK talks only to your Pogoro server and has no telemetry.
