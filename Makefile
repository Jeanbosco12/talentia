.PHONY: install install-dev db data etl train report all serve frontend test lint docker-up docker-pipeline clean

install:
	pip install -e ".[boost,ts]"

install-dev:
	pip install -e ".[all]"

db:              ## démarre PostgreSQL et prépare la base
	docker compose up -d --wait db
	talentia init-db

data:            ## données synthétiques (aucun identifiant requis)
	talentia synth

collect:         ## collecte réelle France Travail (7 derniers jours)
	talentia collect --days 7

etl:
	talentia etl

train:
	talentia train

report:
	talentia report

all:             ## chaîne complète sur données synthétiques
	talentia run-all

serve:           ## dashboard et API sur http://localhost:8000
	talentia serve

frontend:        ## recompile le dashboard (Node 20+)
	cd frontend && npm ci && npm run build

test:
	pytest

lint:
	ruff check src tests scripts

docker-pipeline:
	docker compose --profile pipeline run --rm pipeline

docker-up:
	docker compose up -d --build app

clean:
	rm -rf artifacts reports/experiments data/processed/*.parquet
