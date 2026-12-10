# -*- coding: utf-8 -*-
"""
run_all.py  -  Run the whole simulation workflow in the documented order.

    python run_all.py --quick          # every step with a few repetitions (minutes): checks the workflow
    python run_all.py --full           # the full analysis (many hours; see README)
    python run_all.py --full --from 06_sim_analysis.py      # continue from a given step
    python run_all.py --quick --workers 4                    # set the number of parallel workers

Data: 01_data/clean/vitd_covid_analysis.csv if it exists (original data, not shared), otherwise the synthetic
example 01_data/synthetic/vitd_covid_analysis.csv, which is created first if it is missing.
Quick and full runs write to separate folders (03_outputs/*_quicktest), so a quick run never overwrites results.
The run stops at the first step that fails. A log is written to 03_outputs/logs/run_all_<mode>.txt.
"""
import argparse, os, platform, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / '02_code'
STEPS = ['04_simulation.py', '06_sim_analysis.py', '08_sim_checks.py', '09_mechanism_simulation.py',
         '10_lattice_simulation.py', '12_rf_tuned_simulation.py', '14_mechanism_tests.py']


def versions():
    out = [f'python {platform.python_version()} ({platform.system()} {platform.machine()})']
    for name in ['numpy', 'pandas', 'sklearn', 'xgboost', 'imblearn', 'scipy', 'matplotlib', 'joblib']:
        try:
            out.append(f'{name} {__import__(name).__version__}')
        except Exception:
            out.append(f'{name} MISSING')
    return ' | '.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--quick', action='store_true', help='few repetitions, to check the workflow')
    mode.add_argument('--full', action='store_true', help='the full analysis')
    ap.add_argument('--from', dest='start', default=None, help='start at this step (file name)')
    ap.add_argument('--workers', type=int, default=None, help='parallel workers (default: all cores but one)')
    a = ap.parse_args()

    env = dict(os.environ, IMB_QUICK='1' if a.quick else '0')
    if a.workers:
        env['IMB_WORKERS'] = str(a.workers)
    label = 'quick' if a.quick else 'full'
    logdir = ROOT / '03_outputs' / 'logs'; logdir.mkdir(parents=True, exist_ok=True)
    log = open(logdir / f'run_all_{label}.txt', 'a', encoding='utf-8')

    def say(msg):
        line = f'[{time.strftime("%H:%M:%S")}] {msg}'
        print(line, flush=True); log.write(line + '\n'); log.flush()

    say(f'run_all.py --{label} | {versions()}')
    clean = ROOT / '01_data' / 'clean' / 'vitd_covid_analysis.csv'
    synth = ROOT / '01_data' / 'synthetic' / 'vitd_covid_analysis.csv'
    steps = list(STEPS)
    if not clean.exists() and not synth.exists():
        steps.insert(0, '00_make_synthetic_data.py')
    say('data: ' + ('original (01_data/clean)' if clean.exists() else 'synthetic example (01_data/synthetic)'))
    if a.start:
        if a.start not in steps:
            sys.exit(f'--from: {a.start} is not one of {steps}')
        steps = steps[steps.index(a.start):]

    t_all = time.time()
    for s in steps:
        t = time.time()
        say(f'START {s}')
        r = subprocess.run([sys.executable, str(CODE / s)], cwd=str(ROOT), env=env)
        if r.returncode != 0:
            say(f'FAILED {s} (exit code {r.returncode}) after {(time.time() - t) / 60:.1f} min. '
                f'Fix the problem and continue with:  python run_all.py --{label} --from {s}')
            sys.exit(r.returncode)
        say(f'DONE  {s} in {(time.time() - t) / 60:.1f} min')
    say(f'ALL STEPS DONE in {(time.time() - t_all) / 60:.1f} min. Tables: 03_outputs/tables'
        + ('_quicktest' if a.quick else '') + ', figures: 03_outputs/figures' + ('_quicktest' if a.quick else ''))


if __name__ == '__main__':
    main()
