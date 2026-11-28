.PHONY: install data numpy spark test api docker figures

install:
	pip install -r requirements.txt

data:
	python -m recsys.generate

numpy: data
	python -m recsys.run --engine numpy

spark: data
	python -m recsys.run --engine spark

test:
	pytest -q

api:
	uvicorn api.main:app --reload

figures:
	python scripts/make_figures.py

docker:
	docker compose up --build
