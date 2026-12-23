# Contributing

Issues and pull requests are welcome. For a security issue, follow
[SECURITY.md](SECURITY.md) instead of opening an issue.

## Set up and test

```
python -m venv .venv && . .venv/bin/activate
pip install -e . cloudpickle joblib cryptography tqdm mypy
python -m unittest discover -s tests
mypy --strict pogoro
```

- The tests need no network and no Pogoro account: they run against local
  fakes. Run them with and without the optional extras, since the core
  package must work on the standard library alone.
- Python 3.9 is the oldest supported version; do not use newer syntax or
  library features without a fallback.
- `make dist` builds the wheel and sdist with the hash-pinned tools in
  `requirements-release.txt`, rewrites the sdist with fixed times and owners
  so that the same source gives the same bytes, checks them with
  `twine check --strict`, and updates the hashes in `marketplace/`.
- `make publish` uploads `dist/` as `make dist` left it. It does not rebuild,
  and it refuses unless `dist/` holds just the wheel and sdist whose hashes
  are in the committed `marketplace/`.

## Style

- Standard library only in the core package. Optional dependencies are
  imported lazily, inside the function that needs them.
- Public API changes are additive: new parameters get defaults, and nothing
  that worked is removed without a deprecation first.
- Every behaviour change comes with a test and a `CHANGELOG.md` entry.
- Type hints throughout; `mypy --strict` must pass.
- Never put real API keys or other secrets in code, tests or examples.
- Do not edit the files under `tests/shared/`, or the bytes of
  `pogoro/accel.py`: they are shared with the other Pogoro SDKs and checked by
  hash.

## License

This project is under the Apache License 2.0. By contributing, you agree that
your contribution is licensed under the same terms (inbound = outbound), as
described in section 5 of the license.
