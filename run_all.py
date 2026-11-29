"""Recreate the final R1 analysis from the frozen Supplementary Data workbook."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
MAIN=ROOT
OUT=MAIN/'results'
MODEL=ROOT/'results/groundwater_precipitation.csv'
ENV=dict(os.environ,OPENBLAS_NUM_THREADS='1')
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--gdal-python',default=sys.executable)
a=parser.parse_args()

def call(script,*args,python=sys.executable):
    print(f'Running {Path(script).name}',flush=True)
    subprocess.run([python,str(script),*map(str,args)],cwd=ROOT,env=ENV,check=True)

call(ROOT/'prepare_inputs.py','--gdal-python',a.gdal_python)
for name in ['run_cv.py','run_scale.py']:
    call(MAIN/name,MODEL)
call(MAIN/'area_precip.py',ROOT/'inputs',OUT/'scale_cell_requests.csv',OUT/'scale_area_precip.csv',python=a.gdal_python)
call(MAIN/'summarize.py',MODEL)
call(MAIN/'run_final_audits.py',MODEL,MAIN)
call(MAIN/'run_incremental.py',MODEL,MAIN)
