# Dataset folder

Place your permitted CSV or Excel dataset in this folder locally.

Do not commit identifiable patient data or datasets whose license does not allow redistribution. The `.gitignore` file excludes dataset files by default.

The training command requires the exact target column name:

```bash
python train.py --data data/your_dataset.xlsx --target YOUR_TARGET_COLUMN
```
