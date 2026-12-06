.PHONY: install test generate check-model golden

install:
	pip install -e .

test:
	pytest

generate:
	python -m invoice_eval.generate --n 10 --out data/clean

check-model:
	python -m invoice_eval.check_model

golden:
	python -m invoice_eval.golden run --framework raw
