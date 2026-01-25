#!/usr/bin/env python3
"""
OpusBCI Main Entry Point

Unified script to run training and prediction for the Rice Datathon 2026
Neurotech Challenge.

Usage:
    python run.py --mode full --task primary
    python run.py --mode train --task challenge
    python run.py --mode predict --task primary --checkpoint_dir ./checkpoints/...
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
from datetime import datetime


def run_training(task: str, epochs: int, device: str):
    """Run training script."""
    script = 'train_challenge.py' if task == 'challenge' else 'train.py'
    cmd = [
        sys.executable, script,
        '--epochs', str(epochs),
        '--device', device
    ]
    
    if task != 'challenge':
        cmd.extend(['--task', task])
    
    print(f"\n{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    print(f"{'='*60}\n")
    
    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    return result.returncode


def run_prediction(task: str, checkpoint_dir: str, output_dir: str, device: str, train_epochs: int):
    """Run prediction script."""
    cmd = [
        sys.executable, 'predict.py',
        '--task', task,
        '--output_dir', output_dir,
        '--device', device,
        '--train_epochs', str(train_epochs)
    ]
    
    if checkpoint_dir:
        cmd.extend(['--checkpoint_dir', checkpoint_dir])
    
    print(f"\n{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    print(f"{'='*60}\n")
    
    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    return result.returncode


def find_latest_checkpoint(checkpoints_dir: Path, task: str) -> str:
    """Find the most recent checkpoint directory."""
    if not checkpoints_dir.exists():
        return None
    
    prefix = 'challenge_' if task == 'challenge' else ''
    candidates = [d for d in checkpoints_dir.iterdir() 
                  if d.is_dir() and (not prefix or d.name.startswith(prefix))]
    
    if not candidates:
        return None
    
    # Sort by modification time
    latest = max(candidates, key=lambda d: d.stat().st_mtime)
    return str(latest)


def main():
    parser = argparse.ArgumentParser(
        description='OpusBCI - Rice Datathon 2026 Neurotech Challenge',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline (train + predict)
  python run.py --mode full --task primary

  # Train only
  python run.py --mode train --task primary --epochs 100

  # Predict only (auto-finds latest checkpoint)
  python run.py --mode predict --task primary

  # Predict with specific checkpoint
  python run.py --mode predict --task primary --checkpoint_dir ./checkpoints/20260123_120000
        """
    )
    
    parser.add_argument('--mode', type=str, default='full',
                        choices=['full', 'train', 'predict'],
                        help='Mode: full (train+predict), train, or predict')
    parser.add_argument('--task', type=str, default='primary',
                        choices=['primary', 'challenge'],
                        help='Task: primary or challenge')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--checkpoint_dir', type=str, default=None,
                        help='Checkpoint directory for prediction')
    parser.add_argument('--output_dir', type=str, default='./predictions',
                        help='Output directory for predictions')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device: cuda, mps, cpu, or auto')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode: fewer epochs for testing')
    
    args = parser.parse_args()
    
    # Quick mode
    if args.quick:
        args.epochs = 20
        print("Quick mode enabled: using 20 epochs")
    
    project_root = Path(__file__).parent
    checkpoints_dir = project_root / 'checkpoints'
    
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║                         OpusBCI                              ║
║         Rice Datathon 2026 Neurotech Challenge               ║
╚══════════════════════════════════════════════════════════════╝

Mode:       {args.mode}
Task:       {args.task}
Epochs:     {args.epochs}
Device:     {args.device}
""")
    
    # Run based on mode
    if args.mode in ['full', 'train']:
        print(f"Starting training for {args.task} task...")
        retcode = run_training(args.task, args.epochs, args.device)
        
        if retcode != 0:
            print(f"Training failed with return code {retcode}")
            if args.mode == 'full':
                print("Continuing to prediction anyway...")
    
    if args.mode in ['full', 'predict']:
        # Find checkpoint directory
        checkpoint_dir = args.checkpoint_dir
        if not checkpoint_dir:
            checkpoint_dir = find_latest_checkpoint(checkpoints_dir, args.task)
            if checkpoint_dir:
                print(f"Using latest checkpoint: {checkpoint_dir}")
            else:
                print("No checkpoint found. Will train models during prediction.")
        
        print(f"\nStarting prediction for {args.task} task...")
        retcode = run_prediction(
            args.task, 
            checkpoint_dir, 
            args.output_dir, 
            args.device,
            args.epochs // 2  # Use half epochs for quick training during predict
        )
        
        if retcode != 0:
            print(f"Prediction failed with return code {retcode}")
            sys.exit(retcode)
    
    # Final summary
    predictions_dir = Path(args.output_dir)
    if predictions_dir.exists():
        pred_files = list(predictions_dir.glob('*.npy'))
        
        print(f"""
╔══════════════════════════════════════════════════════════════╗
║                       COMPLETE                               ║
╚══════════════════════════════════════════════════════════════╝

Predictions generated: {len(pred_files)} files
Location: {predictions_dir.absolute()}

Files:""")
        for f in sorted(pred_files)[:10]:
            import numpy as np
            arr = np.load(f, allow_pickle=True)
            print(f"  {f.name}: {arr.shape}")
        
        if len(pred_files) > 10:
            print(f"  ... and {len(pred_files) - 10} more files")
        
        print(f"""
To submit:
1. Zip all .npy files in {predictions_dir}
2. Upload to Devpost with your submission

Good luck!
""")


if __name__ == '__main__':
    main()
