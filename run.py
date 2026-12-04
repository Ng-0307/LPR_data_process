"""Run the public LPR processing workflow."""
import argparse
import os

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '1')

from xiangtan_lpr.pipeline import Pipeline

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Directory of daily pseudonymized CSV files')
    parser.add_argument('--network', required=True, help='Directional topology CSV')
    parser.add_argument('--output', required=True, help='Empty output directory')
    args = parser.parse_args()
    Pipeline(args.input, args.network, args.output).run()
