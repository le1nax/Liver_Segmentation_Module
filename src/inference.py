"""
Inference Pipeline Module

This module orchestrates the inference process, combining data loading
and model prediction.
"""

import logging
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime

from .data_loader import DICOMPreprocessor
from .model import NNUNetModel

logger = logging.getLogger(__name__)


class InferencePipeline:
    """Main inference pipeline for processing patient data"""

    def __init__(
        self,
        model: NNUNetModel,
        preprocessor: DICOMPreprocessor
    ):
        """
        Initialize inference pipeline

        Args:
            model: Initialized nnU-Net model
            preprocessor: DICOM preprocessor instance
        """
        self.model = model
        self.preprocessor = preprocessor

    def predict_single_image(
        self,
        input_file: Path,
        output_file: Path,
        save_probabilities: bool = False
    ) -> bool:
        """
        Run inference on a single image

        Args:
            input_file: Path to input NIfTI file
            output_file: Path to save output segmentation
            save_probabilities: Whether to save probability maps

        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Running inference on {input_file.name}")

            # Create output directory if needed
            output_file.parent.mkdir(exist_ok=True, parents=True)

            # Predict
            self.model.predict_from_files(
                [[str(input_file)]],
                [str(output_file)],
                save_probabilities=save_probabilities,
                overwrite=True,
                num_processes_preprocessing=2,
                num_processes_segmentation_export=2
            )

            logger.info(f"Segmentation saved to {output_file}")
            return True

        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            return False

    def predict_batch(
        self,
        input_files: List[Path],
        output_dir: Path,
        save_probabilities: bool = False
    ) -> List[Path]:
        """
        Run inference on a batch of images

        Args:
            input_files: List of input NIfTI files
            output_dir: Directory to save output segmentations
            save_probabilities: Whether to save probability maps

        Returns:
            List of output file paths
        """
        output_dir.mkdir(exist_ok=True, parents=True)
        output_files = []

        for input_file in input_files:
            output_file = output_dir / input_file.name.replace('_0000.nii.gz', '_seg.nii.gz')

            success = self.predict_single_image(
                input_file,
                output_file,
                save_probabilities=save_probabilities
            )

            if success:
                output_files.append(output_file)

        return output_files

    def process_patient(
        self,
        patient_dir: Path,
        output_dir: Path,
        save_probabilities: bool = False
    ) -> List[Dict]:
        """
        Process a single patient (preprocess + inference)

        Args:
            patient_dir: Patient directory containing DICOM series
            output_dir: Directory to save results
            save_probabilities: Whether to save probability maps

        Returns:
            List of result dictionaries with series info
        """
        patient_id = patient_dir.name
        logger.info(f"\nProcessing patient: {patient_id}")
        logger.info(f"{'='*60}")

        # Preprocess DICOM data
        preprocessed_files = self.preprocessor.preprocess_patient(patient_dir)

        if not preprocessed_files:
            logger.warning(f"No valid series found for patient {patient_id}")
            return []

        # Run inference on each series
        patient_output_dir = output_dir / "segmentations" / patient_id
        patient_output_dir.mkdir(exist_ok=True, parents=True)

        patient_results = []

        for series_name, input_file in preprocessed_files.items():
            output_file = patient_output_dir / input_file.name.replace('_0000.nii.gz', '_seg.nii.gz')

            success = self.predict_single_image(
                input_file,
                output_file,
                save_probabilities=save_probabilities
            )

            if success:
                patient_results.append({
                    'series': series_name,
                    'input': input_file,
                    'output': output_file
                })

        return patient_results

    def process_all_patients(
        self,
        patient_data_dir: Path,
        output_dir: Path,
        save_probabilities: bool = False
    ) -> Dict[str, List[Dict]]:
        """
        Process all patients in a directory

        Args:
            patient_data_dir: Directory containing patient subdirectories OR a single patient directory
            output_dir: Directory to save results
            save_probabilities: Whether to save probability maps

        Returns:
            Dictionary mapping patient IDs to result lists
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)

        # Detect if this is a single patient directory or multiple patients
        # Check if subdirectories contain DICOM files (series directories)
        patient_dirs = []
        subdirs = sorted([d for d in patient_data_dir.iterdir() if d.is_dir()])

        if subdirs:
            # Check if first subdir contains DICOM files
            first_subdir = subdirs[0]
            has_dicom = any(f.suffix.lower() == '.dcm' for f in first_subdir.iterdir() if f.is_file())

            if has_dicom:
                # This is a single patient directory (subdirs are series)
                logger.info(f"Processing single patient: {patient_data_dir.name}")
                patient_dirs = [patient_data_dir]
            else:
                # This contains multiple patient directories
                patient_dirs = subdirs
                logger.info(f"Found {len(patient_dirs)} patients to process")
        else:
            logger.warning(f"No subdirectories found in {patient_data_dir}")
            return {}

        results = {}

        for patient_dir in patient_dirs:
            patient_id = patient_dir.name
            patient_results = self.process_patient(
                patient_dir,
                output_dir,
                save_probabilities=save_probabilities
            )
            results[patient_id] = patient_results

        # Save summary
        self._save_summary(results, output_dir)

        return results

    def _save_summary(self, results: Dict[str, List[Dict]], output_dir: Path):
        """
        Save inference summary to file

        Args:
            results: Dictionary of patient results
            output_dir: Directory to save summary
        """
        summary_file = output_dir / "inference_summary.txt"
        model_info = self.model.get_model_info()

        with open(summary_file, 'w') as f:
            f.write(f"nnU-Net Inference Summary\n")
            f.write(f"{'='*60}\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write(f"Model Configuration:\n")
            f.write(f"  Directory: {model_info['model_dir']}\n")
            f.write(f"  Trainer: {model_info['trainer']}\n")
            f.write(f"  Fold(s): {model_info['fold']}\n")
            f.write(f"  Device: {model_info['device']}\n")
            f.write(f"  Tile step size: {model_info['tile_step_size']}\n")
            f.write(f"  Use mirroring (TTA): {model_info['use_mirroring']}\n\n")

            f.write(f"Processing Summary:\n")
            f.write(f"  Total patients: {len(results)}\n")
            total_series = sum(len(r) for r in results.values())
            f.write(f"  Total series processed: {total_series}\n\n")

            f.write(f"Patient Details:\n")
            f.write(f"{'-'*60}\n")

            for patient_id, patient_results in results.items():
                f.write(f"\nPatient: {patient_id}\n")
                f.write(f"  Series processed: {len(patient_results)}\n")
                for result in patient_results:
                    f.write(f"    - {result['series']}\n")
                    f.write(f"      Input:  {result['input']}\n")
                    f.write(f"      Output: {result['output']}\n")

        logger.info(f"\nInference complete! Summary saved to {summary_file}")


def create_inference_pipeline(
    model_dir: str,
    output_dir: str,
    trainer_class_name: str = "nnUNetTrainer__nnUNetResEncUNetXLPlans__3d_fullres",
    fold: Optional[int] = None,
    device: str = "cuda"
) -> InferencePipeline:
    """
    Factory function to create a complete inference pipeline

    Args:
        model_dir: Path to model directory
        output_dir: Path to output directory
        trainer_class_name: Trainer class name
        fold: Fold number (None for ensemble)
        device: Device to use

    Returns:
        Configured InferencePipeline instance
    """
    # Initialize preprocessor
    preprocessor = DICOMPreprocessor(
        output_dir=str(Path(output_dir) / "preprocessed")
    )

    # Initialize model
    model = NNUNetModel(
        model_dir=model_dir,
        trainer_class_name=trainer_class_name,
        fold=fold,
        device=device
    )

    # Create pipeline
    pipeline = InferencePipeline(
        model=model,
        preprocessor=preprocessor
    )

    return pipeline
