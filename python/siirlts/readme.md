# SIIRLTS Usage

For all invocations, ensure you are in the project root directory.

## Training
Example invocation:
```shell
python ./src/siirlts/siirlts_train.py --environment=sokoban --problems_path=problems/sokoban_unfiltered_train.txt --output_dir=experiments/rltslh/sokoban_s0 --model_path=models/twoheaded_convnet.json --search_budget=4000 --inference_batch_size=32 --mix_epsilon=0.01 --seed=0 --num_train=10000 --num_validate=1000 --num_threads=8 --cluster_level=max --weight_mode=all_count_parent_increment --device_num=0 --ua=1 --ub=1 --alpha=10
```


## Testing
Example invocation:
```shell
python ./src/siirlts/siirlts_test.py --environment=sokoban --problems_path=problems/sokoban_unfiltered_test.txt --output_dir=experiments/rltslh/sokoban_s0 --model_path=models/twoheaded_convnet.json --search_budget=4000 --inference_batch_size=32 --mix_epsilon=0.01 --num_threads=8 --cluster_level=max --weight_mode=all_count_parent_increment --device_num=0 --ua=1 --ub=1 --alpha=10
```
