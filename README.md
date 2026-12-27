# FPL Gym

A thin, deterministic **one-gameweek contextual decision environment** over [FPL Bench v0.1.6](https://github.com/dramdass/fpl-bench/tree/v0.1.6), pinned to [`8454d5cfd6b4cf00637fb88be7d08fbdf5a812ba`](https://github.com/dramdass/fpl-bench/commit/8454d5cfd6b4cf00637fb88be7d08fbdf5a812ba). It exposes a structured reset/step interaction and an optional Gymnasium demo adapter without implementing a second scorer. The benchmark owns legality, transfer accounting, substitution, captaincy, hits, and independent realized-point evaluation. A policy chooses actions.

All observations and outcomes are constructed, fictional fixtures from the public Bench release. No actual FPL players, teams, accounts, historical results, live API calls, forecasts, or trained model are provided. This is not an official Premier League product or a claim of model performance. FPL and related marks belong to their owners.

## Run the example

Python 3.12+ and [`uv`](https://docs.astral.sh/uv/) are sufficient. The dependency is locked to the exact Bench commit; no API credentials or GPU required.

```sh
uv sync --locked --python 3.12
uv run --locked fpl-gym dataset
uv run --locked fpl-gym demo --policy transfer --seed 2 --out runs/transfer
uv run --locked python -m unittest discover -s tests -v
```

Seed `2` selects the published base outcome for the one demo observation. Independent runs with `--policy hold`, `captain`, `transfer`, and `unaffordable` reproduce 32, 37, 46, and rejected respectively. These are the same synthetic Bench fixture outcomes, not experimental performance observations. The CLI refuses to overwrite an existing artifact directory.

## Interaction

```python
from fpl_gym import FplGym
from fpl_gym.baseline import hold_policy

env = FplGym(split="demo")
observation, info = env.reset(seed=2)
action = hold_policy(observation)  # deterministic ID-based 4-4-2, not an LLM
assert env.validate_action(action)["legal"]
terminal_observation, reward, terminated, truncated, result = env.step(action)
assert terminated and not truncated and result["net_points"] == 32
env.export_episode("runs/hold")
env.close()
```

- `reset(seed=..., options={"observation_sha256": ...})` returns a deep copy of the verified predeadline `fpl-visible/v1` observation and public split/digest metadata. The option is optional and restricted to the selected split. Neither outcome, outcome identifier nor oracle hash is returned. A seed selects an unused observation and a precommitted outcome variant. Identical seeds on fresh instances select identical episodes.
- `validate_action(action)` runs the canonical visible-only Bench legality checks, without looking at the realized result. Use it to filter a planner's candidates. The exported `ACTION_SCHEMA` documents the structured JSON action (`transfers`, `starters`, `bench`, `captain`, `vice`, `chip`); dynamic budget, lineup, position, club and chip constraints are checked by Bench. An enumerated discrete action space would be prohibitively large and is not claimed.
- `step(action)` consumes the decision, even if illegal or malformed. It constructs a canonical Bench receipt and calls the independent verifier with the frozen predeadline document and the privately selected postdeadline result. Valid reward is the verified net points. Illegal actions have `net_points: null`, `legal: false`; the finite `invalid_reward` (default `-100`) is an explicit protocol penalty, **not fantasy points or a score in Bench**. Report legality and net points separately; do not rank incomplete policies by raw reward alone.
- The terminal observation is the unchanged predeadline observation, `terminated=True`, `truncated=False`: there is no fabricated next week, time-limit truncation, or forecast. Another `step` requires a reset; reset cannot abandon a pending action or reuse an observation already consumed in that instance. Exhaustion raises `EpisodeExhausted`. `close()` clears the pending data.
- `export_episode(directory)` after a step writes the original observation, canonical candidate receipt, independent report and canonical Bench ATIF v1.8 decision-candidate-only trace. The trace captures the candidate decision, not a model's hidden reasoning or proof of success; the report is separate and bound by digests. No raw oracle is exported. The CLI and tests generate artifacts locally; none is tracked in this repository.

The pure baseline is a normal function `observation -> action`. An LLM using structured output, classical constrained planner, decision model, or eventual reinforcement-learning policy can consume the same contract. The optional adapter below illustrates a Gymnasium integration with an intentionally restricted action space. No RL training has been run.

## Optional Gymnasium demo adapter

```sh
uv sync --locked --extra gymnasium --python 3.12
uv run --locked --extra gymnasium python -m unittest discover -s tests -v
```

```python
import json
from fpl_gym.gymnasium_adapter import DemoEnv, POLICIES
from gymnasium.utils.env_checker import check_env

env = DemoEnv()
check_env(env, skip_render_check=True)
observation, info = env.reset(seed=2)
visible = json.loads(observation)
assert visible["schema"] == "fpl-visible/v1"
assert POLICIES[2] == "transfer"
observation, reward, terminated, truncated, info = env.step(2)
assert reward == 46 and terminated and not truncated
assert info["net_points"] == 46
env.close()
```

`DemoEnv` is a tested Gymnasium 1.2.3 `Env` for **only** the four published actions: `Discrete(4)` selects hold, captain switch, affordable transfer or unaffordable transfer. `Text` carries the actual predeadline JSON (not a numeric model feature vector); a policy must parse it or provide an explicit feature encoder. The last action is deliberately illegal and returns the separate -100 protocol penalty, with no net points. The canonical Bench verifier still scores the action independently; the adapter adds no football rules.

Gymnasium resets can repeat or abandon this public demo; they create a fresh core episode. Repeating seed 2 reproduces the illustrative outcome. This is intentionally not a hidden evaluation or independent sample on each reset. For structured lineup actions, disjoint splits and strict one-use observation episodes, use `FplGym` directly. No general lineup action space, compatible neural feature tensor, vectorized training interface, full-season simulation, or RL performance is claimed.

## Dataset and fair comparisons

The packaged `data/` consists of exact public FPL Bench v0.1.6 fixture bytes, with upstream MIT license preserved. `fixture-lock.json` records each SHA-256; `split-manifest.json` binds the canonical visible/oracle manifests and assigns entire observation digests to splits. The loader rejects changes, mismatched ancestry, split overlap, omitted observations and oracle-family crossings.

| Split | Eligible visible observations | Intended use |
|---|---:|---|
| demo | 1 | Public worked example; six constructed outcome variants stay together |
| train | 3 | Synthetic policy development (budget, banked/paid transfer cases) |
| evaluation | 2 | Separate synthetic regression checks (aggregate gameweeks, chip use) |

Three rejected visible documents are retained only to exercise the canonical input gate; they cannot be selected. All variants of one visible observation remain together. Once an observation is consumed, this instance does not reveal another outcome for it. In a comparison, create a fresh environment per policy on the same ordered observations and seeds, record legality/missing actions and net points, and compare only on common supported cases. For all variants of an observation, freeze one candidate action before using [Bench's grouped policy scorer](https://github.com/dramdass/fpl-bench/blob/v0.1.6/README.md#grouped-policy-benchmark); never adapt actions to individually revealed variants.

**Boundary, not a security sandbox:** the evaluator holds outcome data; a trusted policy is passed only the returned observation. This is public synthetic data, so a malicious Python process with repository access could inspect the source and oracle files or reconstruct seed choices. An actually blind evaluation needs independently controlled processes/filesystems, a private held-out outcome store, and locked submissions. Bench's `run-policy` requires choosing either `--container-image` (isolated non-root OCI container with `--network=none`, `--read-only`, `--cap-drop=ALL`, and resource caps) or `--trusted-local` (a bounded **trusted-local subprocess**, not adversarial isolation). Do not pass the environment or dataset object into an untrusted policy process.

Comparing model policies requires matching information cutoff, observation IDs, rule version, independent scorer, outcome groups, inference/search budget, and model usage/cost. Baseline rules have zero model calls; this repository reports no model-provider leaderboard, historical score, real-team advice, prediction or training metric.

## What is not implemented

- Multiweek episodes would need causally timestamped state transitions, stable player IDs, price and availability snapshots as of each deadline, gameweek/chip/free-transfer evolution, and no future leakage. Bench's one-week transition is not enough to create a realistic future.
- Real data needs lawful acquisition/redistribution permission and independently validated historical provenance, rule changes, fixtures including blank/double weeks, and chronology/split gates. Do not train/evaluate on postdeadline data. Nothing is downloaded from, or written to, a real account.
- A serious training/evaluation corpus requires many deduplicated, time-grouped samples, external oracle custody, baseline and ablation reporting, cost/latency and uncertainty. The tiny public fixture regression split is not a blind or statistical generalization test.

Apache-2.0-licensed original code; upstream fixture license is included alongside the source provenance. No private agent repository or account data is part of this project.
