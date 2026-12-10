# -*- coding: utf-8 -*-
"""
config.py  -  Settings shared by all scripts.

QUICK mode runs every script with a few repetitions, to check the whole workflow in minutes.
Set it in one of two ways:
  - with run_all.py:  python run_all.py --quick   (or --full)
  - when running a script on its own (for example in Spyder): change QUICK_DEFAULT below.

Data: the scripts use 01_data/clean/vitd_covid_analysis.csv if it exists (the original data, not shared),
otherwise the synthetic example dataset 01_data/synthetic/vitd_covid_analysis.csv.
"""
import os
from pathlib import Path

QUICK_DEFAULT = False          # used when a script is run on its own, without run_all.py

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
QUICK = os.environ['IMB_QUICK'] == '1' if 'IMB_QUICK' in os.environ else QUICK_DEFAULT

_CLEAN = ROOT / '01_data' / 'clean' / 'vitd_covid_analysis.csv'
_SYNTH = ROOT / '01_data' / 'synthetic' / 'vitd_covid_analysis.csv'
DATA = _CLEAN if _CLEAN.exists() else _SYNTH
DATA_KIND = 'original data (01_data/clean)' if _CLEAN.exists() else 'synthetic example data (01_data/synthetic)'

# parallel workers: all cores but one, at most 14; override with the IMB_WORKERS environment variable
N_WORKERS = int(os.environ.get('IMB_WORKERS', max(1, min(14, (os.cpu_count() or 2) - 1))))

# files shared between scripts; quick and full runs are kept apart
SIM_DIR = ROOT / '03_outputs' / ('simulation_quicktest' if QUICK else 'simulation')
TAB_DIR = ROOT / '03_outputs' / ('tables_quicktest' if QUICK else 'tables')     # quick runs never overwrite
FIG_DIR = ROOT / '03_outputs' / ('figures_quicktest' if QUICK else 'figures')   # the full results
SCEN_FILE = TAB_DIR / ('simquick_scenarios.csv' if QUICK else 'sim_scenarios.csv')


def check_data():
    """Stop with a clear message if no data file exists; otherwise say which data are used."""
    if not DATA.exists():
        raise SystemExit('No data file found. Run 02_code/00_make_synthetic_data.py first (run_all.py does this).')
    print(f'Data: {DATA_KIND} | mode: {"QUICK" if QUICK else "FULL"} | workers: {N_WORKERS}', flush=True)


def check_scenarios():
    if not SCEN_FILE.exists():
        raise SystemExit(f'{SCEN_FILE.name} not found. Run 04_simulation.py first, in the same mode '
                         f'({"QUICK" if QUICK else "FULL"}).')

