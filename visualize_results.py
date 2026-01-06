#!/usr/bin/env python3
"""
Visualization script for nnU-Net inference results

Usage:
    # Visualize specific patient
    python3 visualize_results.py --patient_id 0000016749

    # Interactive patient selection
    python3 visualize_results.py

    # Specify custom output directory
    python3 visualize_results.py --output_dir my_output --patient_id 0000016749
"""

import sys
import argparse
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.visualizer import visualize_patient_results, visualize_all_patients

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Visualize nnU-Net inference results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Visualize specific patient
  python3 visualize_results.py --patient_id 0000016749

  # Interactive patient selection
  python3 visualize_results.py

  # Custom output directory
  python3 visualize_results.py --output_dir my_results
        """
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(Path(__file__).parent / "inference_output"),
        help="Inference output directory (default: <script_dir>/inference_output)"
    )

    parser.add_argument(
        "--patient_id",
        type=str,
        default="0000016749",
        help="Specific patient ID to visualize (e.g., 0000016749)"
    )

    args = parser.parse_args()

    # Check if output directory exists
    output_dir = Path(args.output_dir)
    if not output_dir.exists():
        logger.error(f"Output directory not found: {output_dir}")
        logger.error("Have you run inference yet? Use run_inference.py first.")
        sys.exit(1)

    # Visualize results
    if args.patient_id:
        logger.info(f"Visualizing patient: {args.patient_id}")
        visualize_patient_results(args.output_dir, args.patient_id)
    else:
        logger.info("Starting interactive patient selection")
        visualize_all_patients(args.output_dir)


if __name__ == "__main__":
    main()
