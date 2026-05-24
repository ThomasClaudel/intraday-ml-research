"""
Main Pipeline Execution Script.

Orchestrates the end-to-end trading-model pipeline. Use ``--steps`` to select
which steps run.

Examples
--------
Run every step from scratch::

    python main.py --steps 0 1 2 3 4 5

Re-run only feature selection + model training against an existing dataset::

    python main.py --steps 2 3 --timestamp 1700000000

Run a different asset universe::

    python main.py --steps 0 --dataset final
"""

import argparse
import logging
import time

from helpers.config import DEFAULT_BROKER, set_global_seed
from helpers.data_dictionary import gen_dataset_direc
from main_steps.step0_data_acq import main as data_acquisition_step0
from main_steps.step1_asse_sel import full_dataset_profitability_analysis
from main_steps.step2_feat_sel import (
    count_feature_occurences as count_feature_occurences_step2,
    create_results_dictionary as create_results_dictionary_step2,
    entire_loop as entire_loop_step2,
    store_actual_names as store_actual_names_step2,
)
from main_steps.step3_pred_mod import full_hpo as full_hpo_step3
from main_steps.step4_ense_eva import ensemble_performance, find_best_models
from main_steps.step5_meta_mod import full_hpo as full_hpo_step5


LOG = logging.getLogger("pipeline")

# Feature-selection search-space constants.
KS = [5, 10, 15]
I_METHODS = ['pc_', 'anova_', 'mi_', 'mrmr_']
E_METHODS = ['lightgbm_', 'mlp_', 'xgboost_', 'rf_']
W_METHODS = ['ga_', 'pso_', 'sa_', 'rfe_']
BASE_MODELS = ['LGBM', 'XGB', 'RF', 'SVM']


# --------------------------------------------------------------------------- #
# Step wrappers
# --------------------------------------------------------------------------- #

def run_step0(timestamp, broker):
    """Acquire historical data and generate technical indicators."""
    LOG.info("STEP 0: data acquisition and feature engineering")
    return data_acquisition_step0(broker=broker, timestamp=timestamp)


def run_step1():
    """Asset profitability / required-accuracy analysis."""
    LOG.info("STEP 1: asset selection and profitability analysis")
    full_dataset_profitability_analysis(is_crypto=False)


def run_step2(timestamp, broker, dataset_name):
    """Filter / embedded / wrapper feature selection."""
    LOG.info("STEP 2: feature selection")
    create_results_dictionary_step2(
        timestamp, KS, I_METHODS, E_METHODS, W_METHODS, BASE_MODELS,
        broker=broker, name=dataset_name,
    )
    entire_loop_step2(timestamp, KS, I_METHODS, E_METHODS, W_METHODS, BASE_MODELS, broker=broker)
    store_actual_names_step2(timestamp, broker)
    count_feature_occurences_step2(timestamp, broker=broker)


def run_step3(timestamp, dataset_name, first_block=None):
    """Deep-learning HPO sweep for each (symbol, timeframe)."""
    LOG.info("STEP 3: prediction-model HPO")
    full_hpo_step3(
        timestamp=timestamp,
        prefix='Hp-3',
        name=dataset_name,
        first_block=first_block,
    )


def run_step4(timestamp, dataset_name):
    """Build per-asset ensembles from the top-N runs of each W&B project."""
    LOG.info("STEP 4: ensemble evaluation")
    for asset_class, datasets in gen_dataset_direc(name=dataset_name).items():
        for dataset in datasets:
            symbol, timeframe = dataset.split('-')
            project_name = f'Hp-3-{symbol}-{timeframe}'
            model_ids = find_best_models(project_name)
            if model_ids:
                ensemble_performance(timestamp, symbol, timeframe, model_ids)
            else:
                LOG.warning("No models found for %s-%s", symbol, timeframe)


def run_step5(dataset_name):
    """Meta-model HPO across the per-asset ensemble outputs."""
    LOG.info("STEP 5: meta-model HPO")
    full_hpo_step5(gen_dataset_direc(name=dataset_name))


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

STEP_FUNCS = {
    0: lambda args: run_step0(args.timestamp, args.broker),
    1: lambda args: run_step1(),
    2: lambda args: run_step2(args.timestamp, args.broker, args.dataset),
    3: lambda args: run_step3(args.timestamp, args.dataset, args.first_block),
    4: lambda args: run_step4(args.timestamp, args.dataset),
    5: lambda args: run_step5(args.dataset),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--steps", type=int, nargs="+", choices=list(STEP_FUNCS),
        default=[0, 1, 2, 3, 4, 5],
        help="Pipeline steps to execute (in order).",
    )
    parser.add_argument(
        "--timestamp", type=int, default=int(time.time()),
        help="Run identifier; defaults to current UNIX time. "
             "Re-use a previous value to resume a partial pipeline.",
    )
    parser.add_argument("--broker", default=DEFAULT_BROKER,
                        help="Broker the raw data was sourced from.")
    parser.add_argument("--dataset", default="custom",
                        help="Asset-universe name (see asset_configs/assets_<name>.json).")
    parser.add_argument("--first-block", default=None,
                        help="Optional <SYMBOL>-<TF> to resume Step 3 from (e.g. BTCUSD-60).")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Enable DEBUG-level logging.")
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    set_global_seed()

    LOG.info("Pipeline run | timestamp=%s broker=%s dataset=%s steps=%s",
             args.timestamp, args.broker, args.dataset, args.steps)

    for step in sorted(args.steps):
        STEP_FUNCS[step](args)

    LOG.info("Pipeline execution completed.")


if __name__ == "__main__":
    main()
