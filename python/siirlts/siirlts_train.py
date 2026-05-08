# Structure Induced Information for Rerooting LTS training script

import argparse
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from libpolicyts.algorithm.bootstrap import train_bootstrap
from libpolicyts.algorithm.rlts import CostMode, SearchInput, SearchOutput, search
from libpolicyts.model.twoheaded_convnet import (
    TwoHeadedConvNetConfig,
    TwoHeadedConvNetLearningInput,
    TwoHeadedConvNetWrapper,
)
from libpolicyts.observation import ObservationShape
from libpolicyts.util import logging as logging
from libpolicyts.util.numeric_limits import NumericLimits
from libpolicyts.util.state_loader import load_problems
from libpolicyts.util.torch_util import init_torch, set_torch_device
from libpolicyts.util.util import EnumAction, split_to_batch, split_train_validate
from pyboulderdash import BoulderDashGameState
from pycraftworld import CraftWorldGameState
from pysokoban import SokobanGameState
from pytsp import TSPDeadlockGameState

# Rerooter
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from siirlts_rerooter import ClusterLevel, RobustMode, SIIRLTSRerooter, WeightMode

# Environments string map
env_map = {
    BoulderDashGameState.name: BoulderDashGameState,
    CraftWorldGameState.name: CraftWorldGameState,
    SokobanGameState.name: SokobanGameState,
    TSPDeadlockGameState.name: TSPDeadlockGameState,
}

ModelT = TwoHeadedConvNetWrapper


class RLTSLearner:
    training_samples: list[Any]

    def __init__(
        self,
        model: ModelT,
        rerooter: SIIRLTSRerooter,
        batch_size: int,
        grad_steps: int,
    ) -> None:
        self.model = model
        self.inference_model = model
        self.rerooter = rerooter
        self.batch_size = batch_size
        self.grad_steps = grad_steps
        self.training_samples = []

    # Set inference model proxy which resides in a separate process
    def set_inference_model(self, model: ModelT) -> None:
        self.inference_model = model

    def checkpoint(self, step: int = -1) -> None:
        self.model.save_checkpoint(step)

    def checkpoint_without_optimizer(self, step: int = -1) -> None:
        self.model.save_checkpoint_without_optimizer(step)

    def get_model(self) -> ModelT:
        return self.model

    # Wrap input problems with inference model proxy
    def wrap_problems(
        self, problems: list[SearchInput]
    ) -> list[tuple[SearchInput, ModelT, SIIRLTSRerooter]]:
        return [
            (problem, self.inference_model, deepcopy(self.rerooter))
            for problem in problems
        ]

    def get_checkpoint(self) -> dict[str, Any]:
        return self.model.get_checkpoint()

    # Take search output and store solution data
    def process_data(self, batch: list[SearchOutput], gen: np.random.Generator) -> None:
        _ = gen
        self.training_samples = []
        for batch_item in batch:
            self.training_samples += [
                TwoHeadedConvNetLearningInput(
                    state.get_observation(), action, cost, batch_item.num_expanded
                )
                for state, action, cost in zip(
                    batch_item.solution_path_states,
                    batch_item.solution_path_actions,
                    batch_item.solution_path_costs,
                )
            ]

    # Model update using stored solution data
    def learning_step(self, gen: np.random.Generator) -> None:
        if len(self.training_samples) == 0:
            return
        for _ in range(self.grad_steps):
            gen.shuffle(self.training_samples)
            batches = split_to_batch(self.training_samples, self.batch_size)
            loss = sum([self.model.train(batch) for batch in batches])
            logging.info("Loss: {:.4f}".format(loss / len(batches)))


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

    logging.init_logger(log_dir=args.output_dir, log_suffix="-train")
    init_torch(args.seed)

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
    if len(problems) < args.num_train + args.num_validate:
        logging.error(
            "Cannot split {} problems into {} train and {} validate.".format(
                len(problems), args.num_train, args.num_validate
            )
        )
        exit(0)

    # Open model config
    if not os.path.exists(args.model_path):
        logging.error(f"File {args.model_path} does not exists.")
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

    # Inputs for search
    indices_train, indices_validate = split_train_validate(
        [i for i in range(len(problems))], args.num_train, args.num_validate, args.seed
    )
    problems_train = [
        SearchInput(
            puzzle_name=f"puzzle_{i}",
            state=problems[i],
            budget=args.search_budget,
            batch_size=args.inference_batch_size,
            mix_epsilon=args.mix_epsilon,
            cost_mode=args.cost_mode,
        )
        for i in indices_train
    ]
    problems_validate = [
        SearchInput(
            puzzle_name=f"puzzle_{i}",
            state=problems[i],
            budget=args.search_budget,
            batch_size=args.inference_batch_size,
            mix_epsilon=args.mix_epsilon,
            cost_mode=args.cost_mode,
        )
        for i in indices_validate
    ]

    learner = RLTSLearner(model, rerooter, args.learning_batch_size, args.grad_steps)

    logging.info(f"loaded {len(problems)} problems")

    num_problems_per_batch = (
        args.num_problems_per_batch
        if args.num_problems_per_batch > 0
        else args.num_threads
    )

    train_bootstrap(
        problems_train=problems_train,
        problems_validate=problems_validate,
        search_algorithm=search,
        learner=learner,
        output_dir=args.output_dir,
        seed=args.seed,
        validate_solved_ratio=args.validation_solved_ratio,
        num_threads=args.num_threads,
        num_problems_per_batch=num_problems_per_batch,
        max_iterations=args.max_iterations,
        max_budget=args.max_budget,
        time_budget=args.time_budget,
    )
    logging.close_logger()


def main():
    parser = argparse.ArgumentParser(
        description="Train SIIRLTS algorithm.",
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
        default=32,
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
        required=True,
        type=int,
    )
    parser.add_argument(
        "--num_train",
        help="Number of training problems to use.",
        required=True,
        type=int,
    )
    parser.add_argument(
        "--num_validate",
        help="Number of validation problems to use.",
        required=True,
        type=int,
    )
    parser.add_argument(
        "--max_iterations",
        help="Maximum number of iterations to run the bootstrap process.",
        required=False,
        type=int,
        default=NumericLimits.I_MAX,
    )
    parser.add_argument(
        "--max_budget",
        help="Maximum search budget.",
        required=False,
        type=int,
        default=int(1e9),
    )
    parser.add_argument(
        "--time_budget",
        help="Maximum time in total thread time.",
        required=False,
        type=int,
        default=60 * 60 * 24 * 365,
    )
    parser.add_argument(
        "--validation_solved_ratio",
        help="Ratio of validation set to exit training.",
        required=False,
        type=float,
        default=0.95,
    )
    parser.add_argument(
        "--grad_steps",
        help="Number of gradient updates per batch iteration.",
        required=False,
        type=int,
        default=10,
    )
    parser.add_argument(
        "--learning_batch_size",
        help="Batch sized used for learning model updates.",
        required=False,
        type=int,
        default=256,
    )
    parser.add_argument(
        "--num_threads",
        help="Number of threads to use.",
        required=False,
        type=int,
        default=1,
    )
    parser.add_argument(
        "--num_problems_per_batch",
        help="Number of problems per batch in the training bootstrap process.",
        required=False,
        type=int,
        default=32,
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
