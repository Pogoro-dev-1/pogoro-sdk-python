# Test, build and release targets for the Python SDK.
.PHONY: test build dist publish

test:
	python3 -m unittest discover -s tests -v

# Build in an isolated temporary environment; never publish artifacts.
build:
	@work=$$(mktemp -d); trap 'rm -rf "$$work"' EXIT; \
	python3 -m venv "$$work/venv" && \
	"$$work/venv/bin/python" -m pip --disable-pip-version-check install -q build 'setuptools>=61' wheel && \
	"$$work/venv/bin/python" -m build --no-isolation --outdir "$$work/dist" . && \
	ls "$$work/dist"

# Build the PyPI release into dist/ with hash-pinned tools, check it with twine,
# and pin the pogoro.python seed listing (marketplace/) to its hashes. Never uploads.
DIST := dist
dist:
	@work=$$(mktemp -d); trap 'rm -rf "$$work"' EXIT; \
	rm -rf $(DIST) build pogoro.egg-info && \
	python3 -m venv "$$work/venv" && \
	"$$work/venv/bin/python" -m pip --disable-pip-version-check install -q --require-hashes -r requirements-release.txt && \
	SOURCE_DATE_EPOCH=$${SOURCE_DATE_EPOCH:-1767225600} "$$work/venv/bin/python" -m build --no-isolation --outdir $(DIST) . && \
	"$$work/venv/bin/python" -m twine check --strict $(DIST)/* && \
	python3 scripts/sdk-release.py $(DIST)

# Upload dist/ to PyPI with a PyPI API token in TWINE_PASSWORD; without it
# nothing is uploaded.
publish: dist
	@test -n "$$TWINE_PASSWORD" || { echo "publish: set TWINE_PASSWORD to a PyPI API token" >&2; exit 2; }
	@work=$$(mktemp -d); trap 'rm -rf "$$work"' EXIT; \
	python3 -m venv "$$work/venv" && \
	"$$work/venv/bin/python" -m pip --disable-pip-version-check install -q --require-hashes -r requirements-release.txt && \
	TWINE_USERNAME=__token__ "$$work/venv/bin/python" -m twine upload --non-interactive $(DIST)/*
