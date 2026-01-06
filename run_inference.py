#!/usr/bin/env python3
"""
Main script to run nnU-Net inference on patient data

This script provides a command-line interface to the inference pipeline.
"""

import sys
import argparse
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

# Inference pipeline components imported in main()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="nnU-Net Inference Pipeline for Liver Segmentation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run inference with ensemble (all folds)
  python run_inference.py --model_dir /path/to/model

  # Run inference with specific fold
  python run_inference.py --model_dir /path/to/model --fold 0

  # Save probability maps
  python run_inference.py --model_dir /path/to/model --save_probabilities

  # Use CPU instead of GPU
  python run_inference.py --model_dir /path/to/model --device cpu
        """
    )

    parser.add_argument(
        "--patient_data_dir",
        type=str,
        default=str(Path(__file__).parent / "patient_data_test"),
        help="Directory containing patient DICOM data (default: <script_dir>/patient_data_test)"
    )

    parser.add_argument(
        "--model_dir",
        type=str,
        default="/home/homesOnMaster/dgeiger/WB/nnUnet_t2liver/full_results/nnUNetTrainer__nnUNetResEncUNetXLPlans__3d_fullres",
        help="Full path to model configuration directory"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(Path(__file__).parent / "inference_output"),
        help="Directory to save inference results (default: <script_dir>/inference_output)"
    )

    parser.add_argument(
        "--trainer_class_name",
        type=str,
        default="nnUNetTrainer__nnUNetResEncUNetXLPlans__3d_fullres",
        help="Trainer class name (default: nnUNetTrainer__nnUNetResEncUNetXLPlans__3d_fullres)"
    )

    parser.add_argument(
        "--fold",
        type=int,
        default=0,
        help="Specific fold to use (default: None for ensemble)"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use for inference (default: cuda)"
    )

    parser.add_argument(
        "--save_probabilities",
        action="store_true",
        help="Save probability maps in addition to segmentations"
    )

    parser.add_argument(
        "--tile_step_size",
        type=float,
        default=0.5,
        help="Tile step size for sliding window (lower = more memory, higher quality). Try 0.7 or 0.8 for low memory (default: 0.5)"
    )

    args = parser.parse_args()

    # Validate inputs
    patient_data_dir = Path(args.patient_data_dir)
    if not patient_data_dir.exists():
        logger.error(f"Patient data directory not found: {patient_data_dir}")
        sys.exit(1)

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        logger.error(f"Model directory not found: {model_dir}")
        sys.exit(1)

    # Log configuration
    logger.info("="*60)
    logger.info("nnU-Net Inference Pipeline")
    logger.info("="*60)
    logger.info(f"Patient data: {patient_data_dir}")
    logger.info(f"Model: {model_dir}")
    logger.info(f"Output: {args.output_dir}")
    logger.info(f"Fold: {'ensemble' if args.fold is None else args.fold}")
    logger.info(f"Device: {args.device}")
    logger.info(f"Tile step size: {args.tile_step_size}")
    logger.info(f"Save probabilities: {args.save_probabilities}")
    logger.info("="*60)

    try:
        # Create inference pipeline
        from src.data_loader import DICOMPreprocessor
        from src.model import NNUNetModel
        from src.inference import InferencePipeline

        # Initialize components
        preprocessor = DICOMPreprocessor(
            output_dir=str(Path(args.output_dir) / "preprocessed")
        )

        model = NNUNetModel(
            model_dir=str(model_dir),
            trainer_class_name=args.trainer_class_name,
            fold=args.fold,
            device=args.device,
            tile_step_size=args.tile_step_size
        )

        pipeline = InferencePipeline(
            model=model,
            preprocessor=preprocessor
        )

        # Run inference on all patients
        results = pipeline.process_all_patients(
            patient_data_dir=patient_data_dir,
            output_dir=Path(args.output_dir),
            save_probabilities=args.save_probabilities
        )

        # Log summary
        logger.info("\n" + "="*60)
        logger.info("Inference Complete!")
        logger.info("="*60)
        logger.info(f"Processed {len(results)} patients")
        total_series = sum(len(r) for r in results.values())
        logger.info(f"Total series: {total_series}")
        logger.info(f"Results saved to: {args.output_dir}")
        logger.info(f"Summary: {args.output_dir}/inference_summary.txt")
        logger.info("="*60)

    except Exception as e:
        logger.error(f"Error during inference: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
