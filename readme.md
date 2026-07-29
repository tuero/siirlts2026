# Structure-Induced Information for Rerooting Levin Tree Search

A reference implementation for Tuero, Jake and Buro, Michael and Orseau, Laurent and Lelis, Levi. "Structure Induced Information for Rerooting Levin Tree Search". Proceedings of the 43rd International Conference on Machine Learning. 2026.


## Supported Environments
The following environments are supported, with each being a separate environment with C++ and python bindings.
See the individual repos for how to use in external projects
- [BoulderDash](https://github.com/tuero/boulderdash_cpp)
- [CraftWorld](https://github.com/tuero/craftworld_cpp_v2)
- [Sokoban](https://github.com/tuero/sokoban_cpp)
- [TSP Gridworld](https://github.com/tuero/tsp_cpp)


## Problems
The problem files for each environment is in the `problems/` directory.


## Published Results
- The model checkpoints and experimental data for all training and testing runs can be found [here](https://drive.google.com/file/d/1Go8HqTZdhwNB5xvnPRSJQZDza_F2qkzs). Download the zip file into `experiments/`, and unzip so that the directory structure is `experiments/siirlts2026/`
- For a smaller download containing only the experimental training and testing runs (no model checkpoints), download [here](https://drive.google.com/file/d/1TjhRjObGMx_23TEDkyPtFEug7IhgvXyH).
- `runs/` contains a text file for the runs which produced these results (you may want to change the cuda device number depending on your hardware setup)
- `notebooks/` contains the a notebook to create the plots and tables
- Note that not all algorithms are 100% deterministic


## C++
The results published use a C++ implementation for speed. 
Algorithm implementations are in [libpolicyts](https://github.com/tuero/libpolicyts) which we pull in as a dependency,
and parameterize using the implemented neural policy/heuristics and environments.

### Building
This project utilizes C++23 features, so you need to ensure your compiler is supported. 
The compiler used to build and test this project is `g++-15.2`.

All dependencies are managed through [vcpkg](https://vcpkg.io/en/), except for `libtorch` (pytorch's C++ frontend). 
The easiest way to get `libtorch` is through the python package.
First, create a virtual environment and install pytorch:
```shell
conda create -n siirlts python=3.12
conda activate siirlts
pip3 install torch torchvision
```

Next, the following environment variables are required for the toolchain packages to be found:
- `CC`: The path to your C compiler
- `CXX`: The path to your C++23 compliant compiler
- `FC`: The path to your Fortran compiler
- `LIBTORCH_ROOT`: The path to the libtorch package, which we will point towards the just installed python package

For example:
```shell
export CC=gcc-15.2
export CXX=g++-15.2
export FC=gfortran-15.2
# Ensure you activated the siirlts virtual environment
export LIBTORCH_ROOT=`python3 -c 'import torch;print(torch.utils.cmake_prefix_path)'`
```

Finally, we use `CMakePresets.json` which sets all the required CMake variables.
```shell
cmake --preset=release-linux
cmake --build --preset=release-linux -- -j8
```

> [!IMPORTANT]
> If you see a CMake warning about an RPATH cycle involving `libtorch/libc10`
> (often caused by vcpkg reusing an older cached build of a dependency which references a different virtual environment),
> delete the build folder, and request to not reuse cached artifacts when configuring:
> `VCPKG_BINARY_SOURCES=clear cmake --preset=debug-linux`


### Training Bootstrap
Ensure you have the following environment variable set, which allows for increased reproducibility for torch
```shell
export CUBLAS_WORKSPACE_CONFIG=:16:8
```

$\sqrt{\text{LTS}}\text{-L}$, $\sqrt{\text{LTS}}\text{-H}$, and $\sqrt{\text{LTS}}\text{-LH}$ are all implemented as the same underlying algorithm, controlled with parameters `ua` and `ub` which is the multiplicative factor in front of the clustering and heuristic rerooter respectively.
- $\sqrt{\text{LTS}}\text{-L}$: `ua=1`, `ub=0`
- $\sqrt{\text{LTS}}\text{-H}$: `ua=0`, `ub=1`
- $\sqrt{\text{LTS}}\text{-LH}$: `ua=1`, `ub=1`

An example run of $\sqrt{\text{LTS}}\text{-LH}$ is given below, which should be ran from the project root directory:
```shell
# root-LTS-LH
./build/release-linux/src/siirlts/siirlts_train             \
    --environment=sokoban                                   \
    --problems_path=problems/sokoban_unfiltered_train.txt   \
    --output_dir=experiments/siirlts2026/rltslh/soko_s0     \
    --model_path=models/twoheaded_convnet.json              \
    --search_budget=4000                                    \
    --inference_batch_size=32                               \
    --mix_epsilon=0.01                                      \
    --seed=0                                                \
    --num_train=49000                                       \
    --num_validate=1000                                     \
    --num_threads=8                                         \
    --cluster_level=max                                     \
    --validation_solved_ratio=0.95                          \
    --device_num=0                                          \
    --ua=1                                                  \
    --ub=1                                                  \
    --alpha=10
```

### Testing Trained Models
Ensure you have the following environment variable set, which allows for increased reproducibility for torch
```shell
export CUBLAS_WORKSPACE_CONFIG=:16:8
```

After training a model, run the test script which follows similar arguments:
```shell
./build/release-linux/src/siirlts/siirlts_test              \
    --environment=sokoban                                   \
    --problems_path=problems/sokoban_unfiltered_test.txt    \
    --output_dir=experiments/siirlts2026/rltslh/soko_s0     \
    --model_path=models/twoheaded_convnet.json              \
    --search_budget=4000                                    \
    --inference_batch_size=32                               \
    --mix_epsilon=0.01                                      \
    --num_threads=8                                         \
    --cluster_level=max                                     \
    --device_num=0                                          \
    --ua=1                                                  \
    --ub=1                                                  \
    --alpha=10
```

### Additional Environments
Each algorithm is templated with a `concept` which must be satisfied for the environment to be used in the algorithm.
```cpp
using Observation = std::vector<float>;

template <typename T>
concept IsEnv = std::equality_comparable<T> && IsSTDHashable<T> && requires(T t, const T ct, const std::string &s) {
    T(s);                                                          // Constructable from string representation
    { t.apply_action(makeval<int>()) } -> std::same_as<double>;    // apply_action with int action and returns cost
    { ct.get_observation() } -> std::same_as<Observation>;         // Observation for policy/heuristic inference
    { ct.get_hash() } -> std::same_as<uint64_t>;                   // get hash
    { ct.is_solution() } -> std::same_as<bool>;                    // Solution check
    { ct.is_terminal() } -> std::same_as<bool>;                    // Terminal check (both solution + non-solution)
    *(&T::num_actions) == makeval<int>();                          // Number of actions
};
```
Then, add the environment as a separte case in `main`


## Python
While the results published are from the C++ implementation, a Python implementation is provided for reference.
The API and runtime args are designed to essentially be the same between the C++ and python codebase.

> [!WARNING]
> This is not fully tested yet.

The implementation is designed to work in the given framework, but it shouldn't take much work to use in your own project.
The base RLTS algorithm resides in [libpolicyts-py](https://github.com/tuero/libpolicyts-py/blob/master/src/libpolicyts/algorithm/rlts.py),
which takes a rerooter that dervices the rerootering weights. 
The rerooter is implemented in `python/siirlts/siirlts_rerooter.py`.

Two protocols are defined which describe the requirements for a supported environment and model, which are both naturally supported in the included framework as a dependency.

```python
Observation = NDArray[np.float32]

# Protocol all environments must implement to be supported
class RLTSEnv(Protocol):
    num_actions: ClassVar[int]
    name: ClassVar[str]

    # Apply an action and optionally get back the step cost
    def apply_action(self, action: int, /) -> None | float: ...
    # Get the observation. The type will depend on what the model expects
    # For this framework, models expect flat observations of arrays of floats 
    def get_observation(self) -> Any: ...
    # Shape of the observation, which model uses to reshape observations once in tensor form
    def observation_shape(self) -> Any: ...
    # Solution check
    def is_solution(self) -> bool: ...
    # Solution and non-solution terminal state
    def is_terminal(self) -> bool: ...

# Protocol all rerooters must implement
class Rerooter(Protocol):
    # Reset the rerooter state
    def reset(self) -> None: ...
    # Initialize rerooter with root node
    def init(self, node: Node) -> None: ...
    # Node was just expanded
    def expanded(self, node: Node) -> None: ...
    # child_node was just generated from current_node
    def generated(self, current_node: Node, child_node: Node) -> None: ...
    # child_node was previously generated and being pruned
    def prev_generated(self, current_node: Node, child_node: Node) -> None: ...
    # Get rerooting weight for this node
    def __call__(self, node: Node) -> float: ...
    # batch inference was just performed
    def batch_inferenced(self) -> None: ...
    # Solution found at the generated node
    def solution_found(self, node: Node) -> None: ...

# Output from supported models must at least have a policy and heuristic
class InferenceOutput(Protocol):
    policy: NDArray[np.float32]
    heuristic: NDArray[np.float32] | float

# Model must implement this protocol to interface with √LTS search
class Model(Protocol):
    def inference(self, batch: list[NDArray[np.float32]]) -> Sequence[InferenceOutput]: ...
```


### Installation
Clone the repo, create a virtual environment, and install.

> [!IMPORTANT]
> Some of the problem environments used in the experiments are C++ implementations with Python bindings, and require a C++20 compiler.
> If you get a `GLIBCXX_3.4.XX not found` error at runtime, 
> then you most likely have an older `libstdc++` in your virtual environment `lib/` 
> which is taking presidence over your system version.
> Either correct your `$PATH`, or update your virtual environment `libstdc++`.

```shell
git clone https://github.com/tuero/siirlts2026.git
cd siirlts2026

conda create -n siirlts python=3.12
conda activate siirlts

pip install ./python
```

### Training Bootstrap
Ensure you have the following environment variable set, which allows for increased reproducibility for torch
```shell
export CUBLAS_WORKSPACE_CONFIG=:16:8
```

$\sqrt{\text{LTS}}\text{-L}$, $\sqrt{\text{LTS}}\text{-H}$, and $\sqrt{\text{LTS}}\text{-LH}$ are all implemented as the same underlying algorithm, controlled with parameters `ua` and `ub` which is the multiplicative factor in front of the clustering and heuristic rerooter respectively.
- $\sqrt{\text{LTS}}\text{-L}$: `ua=1`, `ub=0`
- $\sqrt{\text{LTS}}\text{-H}$: `ua=0`, `ub=1`
- $\sqrt{\text{LTS}}\text{-LH}$: `ua=1`, `ub=1`

An example run of $\sqrt{\text{LTS}}\text{-LH}$ is given below, which should be ran from the project root directory:
```shell
# root-LTS-LH
python ./python/siirlts/siirlts_train.py                    \ 
    --environment=sokoban                                   \
    --problems_path=problems/sokoban_unfiltered_train.txt   \
    --output_dir=experiments/siirlts2026/rltslh/soko_s0     \
    --model_path=models/twoheaded_convnet.json              \
    --search_budget=4000                                    \
    --inference_batch_size=32                               \
    --mix_epsilon=0.01                                      \
    --seed=0                                                \
    --num_train=49000                                       \
    --num_validate=1000                                     \
    --num_threads=8                                         \
    --cluster_level=max                                     \
    --validation_solved_ratio=0.95                          \
    --device_num=0                                          \
    --ua=1                                                  \
    --ub=1                                                  \
    --alpha=10
```


### Testing Trained Model
Ensure you have the following environment variable set, which allows for increased reproducibility for torch
```shell
export CUBLAS_WORKSPACE_CONFIG=:16:8
```

After training a model, run the test script which follows similar arguments:
```shell
python ./python/siirlts/siirlts_test.py                     \
    --environment=sokoban                                   \
    --problems_path=problems/sokoban_unfiltered_test.txt    \
    --output_dir=experiments/siirlts2026/rltslh/soko_s0     \
    --model_path=models/twoheaded_convnet.json              \
    --search_budget=4000                                    \
    --inference_batch_size=32                               \
    --mix_epsilon=0.01                                      \
    --num_threads=8                                         \
    --cluster_level=max                                     \
    --device_num=0                                          \
    --ua=1                                                  \
    --ub=1                                                  \
    --alpha=10
```

