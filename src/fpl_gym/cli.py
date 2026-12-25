"""Small reproducible demo; policies are fixed actions, never model calls."""
import argparse
import json
from .dataset import Dataset
from .environment import FplGym


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("dataset", help="print synthetic split counts")
    demo = sub.add_parser("demo", help="run a fixed beginner action, then verify")
    demo.add_argument("--policy", choices=["hold", "captain", "transfer", "unaffordable"], default="transfer")
    demo.add_argument("--seed", type=int, default=2, help="2 selects the published base outcome; variants are illustrative")
    demo.add_argument("--out", help="new local artifact directory; no overwrite")
    args = parser.parse_args()
    dataset = Dataset()
    if args.command == "dataset":
        print(json.dumps(dataset.summary(), sort_keys=True, indent=2))
        return
    env = FplGym(dataset)
    try:
        _, reset_info = env.reset(seed=args.seed)
        action = dataset._demo_actions[args.policy]
        _, reward, terminated, truncated, info = env.step(action)
        result = {"policy": args.policy, "reset": reset_info, "reward": reward, "terminated": terminated, "truncated": truncated, "evaluation": info}
        if args.out:
            result["artifacts"] = env.export_episode(args.out)
        print(json.dumps(result, sort_keys=True, indent=2))
    finally:
        env.close()

if __name__ == "__main__":
    main()
