# Dataset Download Instructions

The datasets need to be manually downloaded due to network restrictions.

## Steps:

1. Visit: https://github.com/Nouran-Khallaf/idem-candidate-task/releases/latest

2. Download both files:
   - `En-Dataset.csv`
   - `Fr-Dataset.csv`

3. Place them in the `data/` directory:
   ```
   idem-candidate-task/
   ├── data/
   │   ├── En-Dataset.csv  <- Place here
   │   └── Fr-Dataset.csv  <- Place here
   ```

## Verification:

After downloading, run:
```bash
cd idem-candidate-task
python src/01_data_overview.py
```

This will generate comprehensive statistics and analysis of both datasets.
