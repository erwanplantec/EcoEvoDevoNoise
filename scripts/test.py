import os

os.system("JAX_PLATFORMS=cpu uv run -m scripts.run_experiment dev --log=1 -r=1 -s=0 -sf=4 -ss=2 --project=ednn_dev")