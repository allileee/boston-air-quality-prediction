# Build and run the Boston air quality project.
# Usage: make install, then make all  (see README.md)

# Pick the right Python for the OS (the virtual environment lives in a different place on Windows).
ifeq ($(OS),Windows_NT)
    BASE_PY = python
    VENV_PY = .venv/Scripts/python
else
    BASE_PY = python3
    VENV_PY = .venv/bin/python
endif

.PHONY: install data features baseline train plots test all

# Create a virtual environment and install dependencies.
install:
	$(BASE_PY) -m venv .venv
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -r requirements.txt

# Download EPA and weather data, clean it, and build data/processed/dataset.csv.
data:
	$(VENV_PY) src/download_epa.py
	$(VENV_PY) src/download_aqi.py
	$(VENV_PY) src/download_weather.py
	$(VENV_PY) src/clean.py
	$(VENV_PY) src/combine.py

# Build data/processed/features.csv.
features:
	$(VENV_PY) src/features.py

# Make the exploratory figures.
plots:
	$(VENV_PY) src/plots.py

# Score the persistence baseline.
baseline:
	$(VENV_PY) src/baseline.py

# Train and evaluate the models.
train:
	$(VENV_PY) src/train.py

# Run the tests.
test:
	$(VENV_PY) -m pytest

# Run the whole pipeline in order.
all: data features plots baseline train
