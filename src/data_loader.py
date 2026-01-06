"""
DICOM Data Loading and Preprocessing Module

This module handles loading DICOM series and converting them to NIfTI format
for nnU-Net inference.
"""

import logging
from pathlib import Path
from typing import Optional, Dict
import SimpleITK as sitk

logger = logging.getLogger(__name__)


class DICOMPreprocessor:
    """Handles DICOM loading and preprocessing for nnU-Net"""

    def __init__(self, output_dir: str = "preprocessed_images"):
        """
        Initialize DICOM preprocessor

        Args:
            output_dir: Directory to save preprocessed NIfTI files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)

    def load_dicom_series(self, dicom_dir: Path) -> Optional[sitk.Image]:
        """
        Load a DICOM series from directory

        Args:
            dicom_dir: Directory containing DICOM files

        Returns:
            SimpleITK Image or None if loading fails
        """
        try:
            reader = sitk.ImageSeriesReader()
            dicom_files = reader.GetGDCMSeriesFileNames(str(dicom_dir))

            if not dicom_files:
                logger.warning(f"No DICOM files found in {dicom_dir}")
                return None

            reader.SetFileNames(dicom_files)
            image = reader.Execute()

            logger.info(f"Loaded DICOM series: {dicom_dir.name}")
            logger.info(f"  Image size: {image.GetSize()}")
            logger.info(f"  Spacing: {image.GetSpacing()}")

            return image

        except Exception as e:
            logger.error(f"Error loading DICOM series from {dicom_dir}: {e}")
            return None

    def preprocess_patient(self, patient_dir: Path) -> Dict[str, Path]:
        """
        Preprocess all DICOM series for a patient

        Args:
            patient_dir: Patient directory containing DICOM series

        Returns:
            Dictionary mapping series name to preprocessed file path
        """
        patient_id = patient_dir.name
        preprocessed_files = {}

        # Find all DICOM series directories
        series_dirs = [d for d in patient_dir.iterdir() if d.is_dir()]

        logger.info(f"Processing patient {patient_id}: {len(series_dirs)} series found")

        for series_dir in series_dirs:
            series_name = series_dir.name

            # Skip Dixon Quant series
            if 'dixon' in series_name.lower() and 'quant' in series_name.lower():
                logger.info(f"  Skipping Dixon Quant series: {series_name}")
                continue

            # Load DICOM series
            image = self.load_dicom_series(series_dir)

            if image is None:
                continue

            # Save as NIfTI for nnU-Net
            # nnU-Net expects files with _0000.nii.gz suffix for single-channel images
            output_filename = f"{patient_id}_{series_name.replace(' ', '_')}_0000.nii.gz"
            output_path = self.output_dir / output_filename

            sitk.WriteImage(image, str(output_path))
            preprocessed_files[series_name] = output_path

            logger.info(f"  Saved: {output_filename}")

        return preprocessed_files

    def preprocess_single_series(
        self,
        dicom_dir: Path,
        output_filename: str
    ) -> Optional[Path]:
        """
        Preprocess a single DICOM series

        Args:
            dicom_dir: Directory containing DICOM files
            output_filename: Name for output NIfTI file

        Returns:
            Path to preprocessed file or None if failed
        """
        image = self.load_dicom_series(dicom_dir)

        if image is None:
            return None

        # Ensure output filename has correct suffix
        if not output_filename.endswith('_0000.nii.gz'):
            if output_filename.endswith('.nii.gz'):
                output_filename = output_filename.replace('.nii.gz', '_0000.nii.gz')
            elif output_filename.endswith('.nii'):
                output_filename = output_filename.replace('.nii', '_0000.nii.gz')
            else:
                output_filename = f"{output_filename}_0000.nii.gz"

        output_path = self.output_dir / output_filename
        sitk.WriteImage(image, str(output_path))

        logger.info(f"Preprocessed series saved to: {output_path}")
        return output_path
