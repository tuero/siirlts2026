# Structure Induced Information for Rerooting LTS test script

import argparse
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

from libpolicyts.algorithm.bootstrap import test_bootstrap
from libpolicyts.algorithm.rlts import CostMode, SearchInput, search
from libpolicyts.model.twoheaded_convnet import (
    TwoHeadedConvNetConfig,
    TwoHeadedConvNetWrapper,
)
from libpolicyts.observation import ObservationShape
from libpolicyts.util import logging as logging
from libpolicyts.util.numeric_limits import NumericLimits
from libpolicyts.util.state_loader import load_problems
from libpolicyts.util.torch_util import init_torch, set_torch_device
from libpolicyts.util.util import EnumAction
from pyboulderdash import BoulderDashGameState
from pycraftworld import CraftWorldGameState
from pysokoban import SokobanGameState
from pytsp import TSPDeadlockGameState

# Rerooter
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from siirlts_rerooter import ClusterLevel, RobustMode, SIIRLTSRerooter, WeightMode

env_map = {
    BoulderDashGameState.name: BoulderDashGameState,
    CraftWorldGameState.name: CraftWorldGameState,
    SokobanGameState.name: SokobanGameState,
    TSPDeadlockGameState.name: TSPDeadlockGameState,
}

# Environments string map
ModelT = TwoHeadedConvNetWrapper


# Wrapper of models that wraps problems with model
class RLTSModelHolder:
    training_samples: list[Any]

    def __init__(self, phs_model: ModelT, rerooter: SIIRLTSRerooter) -> None:
        self.model = phs_model
        self.inference_model = phs_model
        self.rerooter = rerooter

    def set_inference_model(self, model: ModelT) -> None:
        self.inference_model = model

    def get_model(self) -> ModelT:
        return self.model

    # Wrap input problems with model
    def wrap_problems(
        self, problems: list[SearchInput]
    ) -> list[tuple[SearchInput, ModelT, SIIRLTSRerooter]]:
        return [
            (problem, self.inference_model, deepcopy(self.rerooter))
            for problem in problems
        ]


# Load model from json
def init_model(config: dict[str, Any]) -> ModelT:
    if config["model_type"] == TwoHeadedConvNetWrapper.name:
        ConfigT = TwoHeadedConvNetConfig
        model_config = ConfigT(
            **{
                key: config[key]
                for key in ConfigT.__annotations__.keys()
                if key in config
            }
        )
        return TwoHeadedConvNetWrapper(model_config)
    else:
        msg = f"Unknown model type: {config['model_type']}"
        logging.error(msg)
        exit(0)


def run(parser: argparse.ArgumentParser):
    args = parser.parse_args()

    logging.init_logger(log_dir=args.output_dir, log_suffix="-test")
    init_torch(0)

    logging.info(f"Starting on PID: {os.getpid()}")
    logging.info("Command: " + " ".join(sys.argv))

    # Check input args
    if not os.path.exists(args.problems_path):
        logging.error(f"File {args.problems_path} does not exists.")
        exit(0)
    if args.environment not in [e for e in env_map.keys()]:
        logging.error(f"Unknown environment name: {args.environment}.")
        exit(0)

    # Create list of initial states
    problems, _ = load_problems(args.problems_path, env_map[args.environment])

    if len(problems) == 0:
        logging.error(
            "Problem file {} contained no problems".format(args.problems_path)
        )
        exit(0)

    # Open model config
    if not os.path.exists(args.model_path):
        logging.error(f"File {args.args.model_path} does not exists.")
        exit(0)

    model_config_json = Path(args.model_path).read_text()
    model_config = json.loads(model_config_json)
    model_config["num_actions"] = problems[0].num_actions
    model_config["obs_shape"] = ObservationShape(*problems[0].observation_shape())
    model_config["checkpoint_base_name"] = ""
    model_config["output_path"] = args.output_dir
    set_torch_device(model_config, args.device_num)

    model = init_model(model_config)
    logging.info(f"{str(model)}")

    model.load_checkpoint_without_optimizer(-1)

    # Rerooter
    rerooter = SIIRLTSRerooter(
        robust_mode=args.robust_mode,
        weight_mode=args.weight_mode,
        cluster_level=args.cluster_level,
        graph_update_factor=args.graph_update_factor,
        ua=args.ua,
        ub=args.ub,
        alpha=args.alpha,
        seed=args.seed,
    )

    # Inputs for PHS
    problems_test = [
        SearchInput(
            "puzzle_{}".format(i),
            problem,
            args.search_budget,
            args.inference_batch_size,
            args.mix_epsilon,
            cost_mode=args.cost_mode,
        )
        for i, problem in enumerate(problems)
    ]

    logging.info(f"loaded {len(problems)} problems")
    model_holder = RLTSModelHolder(model, rerooter)

    test_bootstrap(
        problems=problems_test,
        search_algorithm=search,
        model_holder=model_holder,
        output_dir=args.output_dir,
        num_threads=args.num_threads,
        max_iterations=args.max_iterations,
        export_suffix=args.export_suffix,
    )
    logging.close_logger()


def main():
    parser = argparse.ArgumentParser(
        description="Test SIIRLTS algorithm.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--environment",
        help="Environment name.",
        required=True,
        type=str,
        choices=[e for e in env_map.keys()],
    )
    parser.add_argument(
        "--problems_path",
        help="Full path of file containing problem strings.",
        required=True,
        type=str,
    )
    parser.add_argument(
        "--output_dir",
        help="Full directory of output checkpoints and data.",
        required=True,
        type=str,
    )
    parser.add_argument(
        "--model_path",
        help="Full path of input model JSON definition.",
        required=True,
        type=str,
    )
    parser.add_argument(
        "--search_budget",
        help="Initial search budget.",
        required=True,
        type=int,
    )
    parser.add_argument(
        "--inference_batch_size",
        help="Batch size before sending query to model.",
        required=False,
        type=int,
        default=1,
    )
    parser.add_argument(
        "--mix_epsilon",
        help="Percentage to mix with the uniform distribution on the action policy.",
        required=False,
        type=float,
        default=0,
    )
    parser.add_argument(
        "--cluster_level",
        help="Level in the Louvain clustering to sample from",
        required=False,
        type=ClusterLevel,
        action=EnumAction,
        default=ClusterLevel.Half,
    )
    parser.add_argument(
        "--weight_mode",
        help="Weight mode",
        required=False,
        type=WeightMode,
        action=EnumAction,
        default=WeightMode.AllCountParentIncrement,
    )
    parser.add_argument(
        "--robust_mode",
        help="The robust correction mode to use",
        required=False,
        type=RobustMode,
        action=EnumAction,
        default=RobustMode.No,
    )
    parser.add_argument(
        "--cost_mode",
        help="The cost mode to use for calculating the c^r(t) cost",
        required=False,
        type=CostMode,
        action=EnumAction,
        default=CostMode.Slenderness,
    )
    parser.add_argument(
        "--graph_update_factor",
        help="Update frequency factor for the graph update mode",
        required=False,
        type=float,
        default=1.2,
    )
    parser.add_argument(
        "--ua",
        help="Coefficient for clustering rerooter (wa)",
        required=False,
        type=float,
        default=1,
    )
    parser.add_argument(
        "--ub",
        help="Coefficient for heuristic rerooter (wb)",
        required=False,
        type=float,
        default=1,
    )
    parser.add_argument(
        "--alpha",
        help="Inverse temperature for heuristic rerooter",
        required=False,
        type=float,
        default=10,
    )
    parser.add_argument(
        "--seed",
        help="Seed used globally and for libtorch.",
        required=False,
        type=int,
        default=0,
    )
    parser.add_argument(
        "--max_iterations",
        help="Maximum number of iterations to run the bootstrap process.",
        required=False,
        type=int,
        default=NumericLimits.I_MAX,
    )
    parser.add_argument(
        "--num_threads",
        help="Number of threads to use.",
        required=False,
        type=int,
        default=1,
    )
    parser.add_argument(
        "--export_suffix",
        help="Export suffix for metrics.",
        required=False,
        type=str,
        default="",
    )
    parser.add_argument(
        "--device_num",
        help="Device number (CUDA).",
        required=False,
        type=int,
        default=0,
    )
    run(parser)


if __name__ == "__main__":
    main()
