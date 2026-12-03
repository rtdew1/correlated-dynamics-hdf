# scripts/fit.py: fits one model (CML, GPDH, or HDF in its mcdh_global, mcdh_full and mcdh_me forms) to the
# IRI panel (data/cat.csv, or --data-path for a CSV in the same schema) with NUTS, holding out the last
# --n_periods_holdout quarters, and saves the posterior as <outdir>/<name>-<timestamp>.nc.
# scripts/fits/fits.json lists every fit the paper uses with its command (scripts/fits/run_<id>.sh).
# Run: python scripts/fit.py --model mcdh_global --kernel matern32 --n_global_f 4 --n_warmup 800 --n_samples 200 --name hdf_v1_f4_m32

# Imports
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, so `import hdf` works from any cwd
from hdf import paths
from datetime import datetime
import argparse
import os

from hdf import data_processing
from hdf import model
from hdf import inference


# Parse arguments
parser = argparse.ArgumentParser()
parser.add_argument('--model', choices=['mixed_logit', 'gpdh', 'mcdh_global', 'mcdh_full', "mcdh_me"], default='mcdh_global', help='Which model to use?')
parser.add_argument('--n_warmup', type=int, help='Number of warmup MCMC samples')
parser.add_argument('--n_samples', type=int, help='Number of regular MCMC samples')
parser.add_argument('--name', default='mcdh', help='Name of run')
parser.add_argument('--seed', type=int, default=0,
    help='Seed for simulation and MCMC')
parser.add_argument('--kernel', choices=['matern12', 'matern32', 'rw'], default='matern32',
    help='Kernel used in Gaussian processes')
parser.add_argument('--n_global_f', type=int, help='Number of global factors (ignored if model has no global factors)')
parser.add_argument('--n_ind_f', type=int, default=0, help='Number of individual-level factors (ignored if model has no individual-level factors)')
parser.add_argument('--n_cat_f', type=int, default=0, help='Number of category-level factors (ignored if model has no category-level factors)')
parser.add_argument('--test_type', choices=['fore'], default='fore',
    help='Type of test to perform')
parser.add_argument('--include-determ', action='store_true', dest='incldet', default=False)
parser.add_argument('--outdir', default=str(paths.CHAINS_DIR),
    help='outdir to store output file(s) in (default outputs/chains, or $HDF_CHAINS_DIR)')
parser.add_argument('--max_tree_depth', type=int, default=10,
    help='NUTS max tree depth (default 10 = numpyro default; the paper\'s chains saturate it)')
parser.add_argument('--n_people', type=int, default=None)
parser.add_argument('--track_memory', action='store_true', default=False)
parser.add_argument('--data', default='iri', choices=['iri', 'me'])
parser.add_argument('--data-path', dest='data_path', default=None,
    help='CSV in the cat.csv schema to read instead of the file --data names (e.g. simulated_example/data/cat.csv)')
parser.add_argument('--n_periods_holdout', type=int, default=4)
# Observed (macroeconomic) factors, for mcdh_me
parser.add_argument('--macro_names', nargs = '+', type = str, default = None, 
                    help = "Column name in the data dict to use as macro series (required for mcdh_me)")
parser.add_argument('--macro_csv', type = str, default = None,
                    help = 'Path to CSV with the macro time series (quarter, <macro_names>)')
parser.add_argument('--standardize_macro', action = 'store_true', default = False, 
                    help = "Z-score macro series before using it (recommended)")
args = parser.parse_args()

for arg in vars(args):
    print(f'{arg}: {getattr(args, arg)}')

outdir = args.outdir
if not os.path.exists(outdir):
    os.makedirs(outdir)

# Construct file name
time = str(datetime.now().replace(microsecond=0))
time = time.replace(' ', '-').replace(':', '_')
path = f'{outdir}/{args.name}-{time}'

# Set data path
if args.data == 'iri':
    data_path = str(paths.CAT_CSV)
elif args.data == 'me':
    data_path = str(paths.CAT_CSV)
else:
    raise ValueError('Invalid data source')
if args.data_path is not None:
    data_path = os.path.expanduser(args.data_path)

# Process the data at data_path:
data, n_brands_per_cat = data_processing.process(data_path, 
                                                 n_people=args.n_people, 
                                                 data_source=args.data
                                                 )

if args.macro_csv and args.macro_names:
    data = data_processing.attach_macro_series(data, 
                                               args.macro_csv, 
                                               args.macro_names, 
                                               args.standardize_macro
                                               )

# Create train mask
if args.test_type == 'fore':
    n_periods_train = data['period'].max() - (args.n_periods_holdout - 1)
    train_mask = data['period'] < n_periods_train
else:
    raise ValueError('Invalid test type')

# Perform train-test split
X_train = data['X'][train_mask]
y_train = data['y'][train_mask]

# Obtain model and run MCMC
model = model.get_model(
    model_type=args.model, 
    data=data, 
    n_brands_per_cat=n_brands_per_cat, 
    train_mask=train_mask,
    n_global_factors=args.n_global_f,
    n_cat_factors=args.n_cat_f,
    n_ind_factors=args.n_ind_f,
    kernel=args.kernel, 
    include_deterministics=args.incldet,
    macro_names = args.macro_names
)
nc_path = path + ".nc"
inference.run_mcmc(
    model=model, 
    X=X_train, 
    y=y_train, 
    seed=args.seed, 
    name=nc_path, 
    num_warmup=args.n_warmup,
    num_samples=args.n_samples,
    max_tree_depth=args.max_tree_depth,
    track_memory=args.track_memory
)
