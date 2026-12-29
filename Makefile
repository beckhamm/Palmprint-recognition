.PHONY: install data benchmark smoke test lint
PY ?= python
install:
	$(PY) -m pip install -r requirements.txt
data:
	$(PY) scripts/download_tongji.py data/tongji
benchmark: data
	PYTHONPATH=src $(PY) -m palmprint.run --data data/tongji/ROI --out reports
smoke:
	PYTHONPATH=src $(PY) -m palmprint.run --synthetic --out /tmp/palm-smoke
test:
	PYTHONPATH=src $(PY) -m pytest -q
lint:
	ruff check .
