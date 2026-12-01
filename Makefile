# Market Prediction — common tasks
PYTHON ?= python3
VENV   := backend/.venv
PY     := $(VENV)/bin/python
# Fall back to a user-local Node install if npm is not already on PATH.
export PATH := $(PATH):$(HOME)/.local/node/bin

.PHONY: install install-backend install-frontend run-backend run-frontend test backtest improve improve-daily reconcile build clean

install: install-backend install-frontend

install-backend:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r backend/requirements.txt

install-frontend:
	cd frontend && npm install

run-backend:
	cd backend && .venv/bin/python -m uvicorn app.main:app --reload --port 8000

run-frontend:
	cd frontend && npm run dev

test:
	cd backend && .venv/bin/python -m pytest -q

backtest:
	cd backend && .venv/bin/python -m app.services.backtest AAPL TSLA MSFT AMZN NVDA JPM XOM KO --origins 8 --horizon 30

# Self-improvement loop: compare forecasts with actual prices, diagnose errors,
# try fixes, promote only out-of-sample winners (~2-4 min per iteration).
improve:
	cd backend && .venv/bin/python -m app.improve.loop --iterations 3

improve-daily:
	cd backend && .venv/bin/python -m app.improve.loop --iterations 2 --every 24

reconcile:
	cd backend && .venv/bin/python -m app.improve.reconcile

build:
	cd frontend && npm run build

clean:
	rm -rf backend/.model_cache frontend/dist

# Forget everything the self-improvement loop learned (champion, history, ledger)
reset-improvement:
	rm -rf backend/.improve
