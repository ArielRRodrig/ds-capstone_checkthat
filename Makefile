SHELL := /bin/bash

.PHONY: setup
setup:
	pyenv local 3.14.10
	python -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -r requirements_dev.txt

.PHONY: data
data:
	.venv/bin/python -m modeling.download_data
