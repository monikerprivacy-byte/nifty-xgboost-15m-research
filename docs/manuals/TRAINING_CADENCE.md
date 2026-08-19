# Training Cadence (Daily + Weekly)

## Quick Run

```bash
./run_training_cadence.sh
```

Default behavior:
- `mode=auto`
- Weekly deep scan on `SUN`
- Daily profile: `LAST_120D`
- Weekly profile: `LAST_180D_DEEP_SCAN (Best)`
- Data source: `AUTO` (dual profile will use intraday + eod if enabled in settings)

## Manual Mode

```bash
./venv/bin/python run_training_cadence.py --mode daily
./venv/bin/python run_training_cadence.py --mode weekly
./venv/bin/python run_training_cadence.py --mode auto --weekly-day SAT
```

## Dry Run (Plan Only)

```bash
./venv/bin/python run_training_cadence.py --dry-run
```

## Override Profiles

```bash
./venv/bin/python run_training_cadence.py \
  --mode weekly \
  --weekly-profile "LAST_180D_DEEP_SCAN (Best)" \
  --data-source AUTO
```
