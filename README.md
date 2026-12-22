# Planning costs for JEPA world models

In TwoRoom, an agent has to reach a goal shown in an image. The goal may be just across a wall, with the nearest doorway at the other end of the room.

A planner uses [LeWorldModel](https://arxiv.org/abs/2603.19312) to predict where different action sequences will lead. These experiments change how the planner ranks those predictions while keeping the model and search budget fixed within each comparison.

| TwoRoom task | Baseline | Change | Success rate |
|---|---|---|---:|
| Fixed layout | Compare image embeddings | Add estimated position | 68.0% → **89.8%** |
| Unseen layouts | Score the final prediction | Sum the costs of all five predictions | 47.7% → **64.5%** |

The red dot must reach the green circle (within 16 pixels of the goal). Each pair of runs below shares the same layout, start and goal.

## 1. Measuring distance to the goal

**Baseline.** The planner predicts an image embedding for the end of each 25-step plan. It picks the plan whose embedding is closest to the goal image’s embedding.

**Adding position.** A linear probe trained on 400 labeled images estimates the agent’s x and y coordinates from an embedding. Applying it to both the predicted and goal embeddings gives a second measure of distance. The combined cost uses both squared distances.

```python
cost = position_distance_sq + 3 * embedding_distance_sq
```

![Embedding distance alone on the left and the combined cost on the right.](assets/tworoom.gif)

*In the top row, adding position helps the agent reach the goal while the baseline gets stuck in a corner. In the bottom row, both agents succeed. The combined cost cuts the trip from 119 steps to 40.*

The goal images come from recorded trajectories, either 25 or 100 steps after the starting frame. For the 100-step goals, position alone accounts for most of the improvement. For the 25-step goals, the two costs perform similarly on their own and work best together.

| Planning cost | Goal 25 steps ahead | Goal 100 steps ahead | Overall success |
|---|---:|---:|---:|
| Embedding only | 91.5% | 44.5% | 68.0% |
| Position only | 90.5% | 77.8% | 84.1% |
| Embedding + position | **99.8%** | **79.8%** | **89.8%** |

## 2. Scoring progress along a plan

In this experiment, door locations and room colors vary. A predictor trained with a fine-tuned LeWorldModel encoder uses image patches to account for the layout. It predicts embeddings at steps 5, 10, 15, 20 and 25. The agent executes the first five steps, then replans.

**Terminal cost.** The baseline scores only step 25. A plan that reaches the goal early and stays there can tie with one that waits until the last step. Each time the agent replans, it can put off the same move again.

**Summed cost.** Adding the distances at all five steps rewards earlier progress. The predictor already returns all five embeddings in one forward pass.

```python
distance_sq = (pred_z - goal_z).square().sum(-1)
terminal = distance_sq[..., -1]
summed = distance_sq.sum(-1)
```

![Terminal cost on the left and summed cost on the right, compared on two door layouts.](assets/costs.gif)

*Top row — Both agents cross the wall, but only summed cost gets the agent to the goal. Bottom row — With terminal cost, the agent takes the lower doorway and reaches the goal. With summed cost, it stalls at the wall.*

Across 63 unseen layouts, summed cost sharply reduces timeouts in the goal room. The tradeoff is a smaller increase in timeouts in the starting room.

| Outcome | Terminal cost | Summed cost |
|---|---:|---:|
| Reached the goal | 47.7% | **64.5%** |
| Timed out in the goal room | 23.6% | 2.1% |
| Timed out in the starting room | 28.7% | 33.3% |

Each column covers all episodes. Timeout categories use the agent’s final position.

<details>
<summary>Evaluation details</summary>

- **Fixed layout.** 200 tasks per goal offset, two planner seeds and five rounds of iCEM with 64 candidates per round. The agent has 50 steps for the 25-step goals and 150 for the 100-step goals. Probe training and evaluation use separate episodes.
- **Unseen layouts.** 504 tasks across 63 layouts, two training seeds, two planner seeds and an 80-step limit. Both costs use the adapted patch-conditioned predictor (B3) and five rounds of iCEM with 128 candidates per round.
- **Uncertainty.** The 95% paired bootstrap intervals for the absolute success-rate gains are +16.9 to +26.6 pp on the fixed layout and +13.3 to +20.0 pp on unseen layouts. Resampling uses source episodes and whole layouts, respectively.

</details>

## Reproduction

Use Python 3.10+, Git and CUDA PyTorch. Place the [TwoRoom checkpoint](https://huggingface.co/quentinll/lewm-tworooms) files (`config.json` and `weights.pt`) under `$STABLEWM_HOME/checkpoints/lewm-tworooms/`.

```bash
export STABLEWM_HOME=/path/to/stablewm
python -m pip install -e . -r requirements.txt
```

### Fixed layout

Unpack `tworoom.h5` from the [LeWM collection](https://huggingface.co/collections/quentinll/lewm).

```bash
python scripts/exp1_readout_goodhart.py --dataset /path/to/tworoom.h5 --n-eval 200 --seed 2026 --out runs/exp1.json
```

<details>
<summary>Train and evaluate the variable-layout models</summary>

The reported results use a saved split and trained weights that are not bundled here. The commands below generate a new split, train both seeds and evaluate the six model and cost combinations. B0 uses the global embedding. B3 also attends to image patches. The full training images alone occupy about 15 GiB of GPU memory.

```bash
mkdir -p runs
python -c 'import json; from jepa_plan.env import evaluation_set; print(json.dumps(evaluation_set()))' > runs/layouts.json

for seed in 0 1
do
  enc="checkpoints/v38/adapt/s${seed}"
  python scripts/train_adapt.py --stage adapt --seed "$seed" --out "$enc"
  for arm in B0 B3
  do
    width=128
    if [ "$arm" = B0 ]; then width=148; fi
    name="${arm}_w${width}_s${seed}"
    python scripts/train_adapt.py --stage predictor --arm "$arm" --steps 20000 --seed "$seed" --out "checkpoints/v37/models/$name"
    python scripts/train_adapt.py --stage predictor --arm "$arm" --steps 20000 --seed "$seed" --enc "$enc/weights.pt" --out "checkpoints/v38/models/${name}_es${seed}"
  done
done
python scripts/exp2_adapt_and_sumcost.py --manifest runs/layouts.json --ckpt-root checkpoints --out runs/exp2.json
```

</details>
