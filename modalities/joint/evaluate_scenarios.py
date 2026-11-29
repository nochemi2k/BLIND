#!/usr/bin/env python3
"""
Quick check of a checkpoint of modalities/joint/train.py: greedy exact-match accuracy on the fixed
validation examples of every input combination (enable_joint.SCENARIOS), as printed during training.

    python modalities/joint/evaluate_scenarios.py --checkpoint checkpoints/joint2_epoch_54.pt --device cuda

--split val (default; the same examples as in training with the same --seed) or test; --scenario-size
examples per combination (default 512); --model-size, --joint-dir, --nmr-dir, --flow-path as in train.py.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import enable_joint
from enable_joint import enable_ms

import numpy as np
import sentencepiece as spm
import torch

from blind.device import add_device_arg, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--scenario-size", type=int, default=enable_joint.SCENARIO_SIZE)
    parser.add_argument("--model-size", default="large", choices=sorted(enable_ms.enable_ea.MODEL_SIZES))
    parser.add_argument("--joint-dir", default=enable_joint.JOINT_DIR)
    parser.add_argument("--nmr-dir", default=enable_joint.NMR_DIR)
    parser.add_argument("--flow-path", default=enable_ms.enable_ea.FLOW_PATH)
    parser.add_argument("--multiplicity-codes-path", default="src/blind/data/multiplicity_codes_nmrexp.json")
    parser.add_argument("--solvent", default="CDCl_3")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42, help="As --seed of train.py, so the examples are the same.")
    parser.add_argument("--output-json", default=None)
    add_device_arg(parser)
    args = parser.parse_args()
    enable_ms.enable_ea.MODEL_SIZE = args.model_size
    enable_ms.enable_ea.FLOW_PATH = args.flow_path
    enable_joint.JOINT_DIR, enable_joint.NMR_DIR, enable_joint.SCENARIO_SIZE = args.joint_dir, args.nmr_dir, args.scenario_size

    device = resolve_device(args.device)
    tokenizer = spm.SentencePieceProcessor()
    tokenizer.load(str(Path(args.joint_dir) / "smiles_tokenizer.model"))
    nmr, ms_only, store = enable_joint.build_split(args.split, tokenizer, args.multiplicity_codes_path, args.solvent, 275)
    scenarios = enable_joint.scenario_examples(nmr, ms_only, store, seed=args.seed)

    model = enable_ms.build_model(tokenizer, smiles_pad_token=tokenizer.pad_id()).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    accuracy = enable_joint.scenario_accuracy(model, scenarios, tokenizer, device, args.batch_size)

    print(f"{args.checkpoint} ({args.split}, {args.scenario_size} examples per combination)")
    for name, value in accuracy.items():
        print(f"  {name:12s} {value:.3f}")
    print(f"  {'mean':12s} {np.mean(list(accuracy.values())):.3f}")
    if args.output_json:
        json.dump({"checkpoint": args.checkpoint, "split": args.split, "accuracy": accuracy}, open(args.output_json, "w"), indent=2)


if __name__ == "__main__":
    main()
