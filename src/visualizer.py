"""
Visualization Module for nnU-Net Inference Results

This module provides interactive visualization of preprocessed images and
segmentation predictions.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.widgets import Slider
import nibabel as nib
from pathlib import Path
from typing import Optional, Tuple
import logging
import tifffile

logger = logging.getLogger(__name__)


class InferenceVisualizer:
    """Interactive visualizer for inference results"""

    def __init__(
        self,
        preprocessed_dir: str,
        segmentation_dir: str,
        patient_id: str
    ):
        """
        Initialize visualizer

        Args:
            preprocessed_dir: Directory containing preprocessed NIfTI files
            segmentation_dir: Directory containing segmentation results
            patient_id: Patient ID to visualize
        """
        self.preprocessed_dir = Path(preprocessed_dir)
        self.segmentation_dir = Path(segmentation_dir)
        self.patient_id = patient_id

        # Find matching files
        self.image_files = sorted(list(self.preprocessed_dir.glob(f"{patient_id}*_0000.nii.gz")))
        self.pred_files = sorted(list(self.segmentation_dir.glob(f"{patient_id}*_seg.nii.gz")))

        logger.info(f"Found {len(self.image_files)} images and {len(self.pred_files)} predictions")

    def load_nifti(self, file_path: Path) -> np.ndarray:
        """
        Load NIfTI file

        Args:
            file_path: Path to NIfTI file

        Returns:
            Image data as numpy array
        """
        img = nib.load(str(file_path))
        data = img.get_fdata()
        return data

    def save_as_tiff(self, data: np.ndarray, output_path: Path) -> Path:
        """
        Save 3D numpy array as TIFF stack

        Args:
            data: 3D numpy array
            output_path: Path to save TIFF file

        Returns:
            Path to saved TIFF file
        """
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save as TIFF
        tifffile.imwrite(str(output_path), data.astype(np.float32))
        logger.info(f"Saved TIFF: {output_path}")

        return output_path

    def load_tiff(self, tiff_path: Path) -> np.ndarray:
        """
        Load TIFF stack

        Args:
            tiff_path: Path to TIFF file

        Returns:
            3D numpy array
        """
        return tifffile.imread(str(tiff_path))

    def show_results(self):
        """
        Show interactive visualization of all results
        """
        if not self.image_files:
            logger.error("No preprocessed images found")
            return

        # Process each series separately
        for img_file in self.image_files:
            # Find corresponding prediction
            pred_file = None
            base_name = img_file.stem.replace('_0000.nii', '')

            for pf in self.pred_files:
                if base_name in pf.stem:
                    pred_file = pf
                    break

            if pred_file is None:
                logger.warning(f"No prediction found for {img_file.name}")
                continue

            # Load images from NIfTI
            logger.info(f"Loading NIfTI files for {base_name}")
            src_image = self.load_nifti(img_file)
            pred_image = self.load_nifti(pred_file)

            if src_image.shape != pred_image.shape:
                logger.warning(f"Shape mismatch: {img_file.name} vs {pred_file.name}")
                continue

            # Convert to TIFF
            tiff_output_dir = self.segmentation_dir.parent.parent / "tiff_exports"
            t2_tiff_path = tiff_output_dir / f"{base_name}_t2.tiff"
            seg_tiff_path = tiff_output_dir / f"{base_name}_seg.tiff"

            logger.info(f"Converting to TIFF format...")
            self.save_as_tiff(src_image, t2_tiff_path)
            self.save_as_tiff(pred_image, seg_tiff_path)

            # Visualize (pass paths, not loaded arrays)
            self._visualize_tiff_stacks(t2_tiff_path, seg_tiff_path, base_name)

    def _visualize_tiff_stacks(
        self,
        t2_tiff_path: Path,
        seg_tiff_path: Path,
        series_name: str
    ):
        """
        Create interactive matplotlib visualization from TIFF files

        Args:
            t2_tiff_path: Path to T2 TIFF file
            seg_tiff_path: Path to segmentation TIFF file
            series_name: Name of the series
        """
        logger.info("Loading TIFF files for visualization...")

        # Load TIFFs
        t2_stack = self.load_tiff(t2_tiff_path)
        seg_stack = self.load_tiff(seg_tiff_path)

        logger.info(f"T2 shape: {t2_stack.shape}, Seg shape: {seg_stack.shape}")

        # Transpose to get (z, y, x) for easier slicing
        t2_stack = np.transpose(t2_stack, (2, 1, 0))
        seg_stack = np.transpose(seg_stack, (2, 1, 0))

        num_slices = t2_stack.shape[0]
        slice_idx = num_slices // 2

        # Normalization
        norm = mcolors.Normalize(
            vmin=np.percentile(t2_stack[slice_idx], 1),
            vmax=np.percentile(t2_stack[slice_idx], 99)
        )
        mask_norm = mcolors.Normalize(vmin=0, vmax=1)

        # Create figure
        fig, axes = plt.subplots(3, 1, figsize=(15, 12))
        fig.suptitle(f'Patient: {self.patient_id} - {series_name}', fontsize=16, fontweight='bold')

        # Plot initial images
        im_input = axes[0].imshow(
            t2_stack[slice_idx],
            norm=norm,
            cmap='gray',
            interpolation='nearest'
        )

        im_overlay_input = axes[1].imshow(
            t2_stack[slice_idx],
            norm=norm,
            cmap='gray',
            interpolation='nearest'
        )
        im_overlay_pred = axes[1].imshow(
            seg_stack[slice_idx],
            norm=mask_norm,
            alpha=0.5,
            cmap='Reds',
            interpolation='nearest'
        )

        im_pred = axes[2].imshow(
            seg_stack[slice_idx],
            cmap='Reds',
            norm=mask_norm,
            interpolation='nearest'
        )

        # Set titles
        axes[0].set_title(f'T2 Image (Slice {slice_idx}/{num_slices})')
        axes[1].set_title('Overlay: T2 + Segmentation')
        axes[2].set_title('Segmentation Only')

        for ax in axes:
            ax.axis('off')

        # Add colorbar
        plt.colorbar(im_input, ax=axes[0], fraction=0.046, pad=0.04)
        plt.colorbar(im_pred, ax=axes[2], fraction=0.046, pad=0.04)

        # Slice slider
        ax_slider = plt.axes([0.2, 0.02, 0.6, 0.02])
        slider = Slider(ax_slider, 'Slice', 0, num_slices - 1, valinit=slice_idx, valstep=1)

        def update(val):
            slice_idx = int(slider.val)

            # Update normalization for current slice
            norm_updated = mcolors.Normalize(
                vmin=np.percentile(t2_stack[slice_idx], 1),
                vmax=np.percentile(t2_stack[slice_idx], 99)
            )

            im_input.set_data(t2_stack[slice_idx])
            im_input.set_norm(norm_updated)

            im_overlay_input.set_data(t2_stack[slice_idx])
            im_overlay_input.set_norm(norm_updated)

            im_overlay_pred.set_data(seg_stack[slice_idx])
            im_pred.set_data(seg_stack[slice_idx])

            axes[0].set_title(f'T2 Image (Slice {slice_idx}/{num_slices})')

            fig.canvas.draw_idle()

        slider.on_changed(update)

        plt.tight_layout(rect=[0, 0.05, 1, 0.96])
        plt.show()


def visualize_patient_results(
    output_dir: str,
    patient_id: str
):
    """
    Visualize results for a specific patient

    Args:
        output_dir: Inference output directory
        patient_id: Patient ID to visualize
    """
    output_path = Path(output_dir)
    preprocessed_dir = output_path / "preprocessed"
    segmentation_dir = output_path / "segmentations" / patient_id

    if not preprocessed_dir.exists():
        logger.error(f"Preprocessed directory not found: {preprocessed_dir}")
        return

    if not segmentation_dir.exists():
        logger.error(f"Segmentation directory not found: {segmentation_dir}")
        return

    visualizer = InferenceVisualizer(
        preprocessed_dir=str(preprocessed_dir),
        segmentation_dir=str(segmentation_dir),
        patient_id=patient_id
    )

    visualizer.show_results()


def visualize_all_patients(output_dir: str):
    """
    Show menu to select patient for visualization

    Args:
        output_dir: Inference output directory
    """
    output_path = Path(output_dir)
    segmentation_dir = output_path / "segmentations"

    if not segmentation_dir.exists():
        logger.error(f"Segmentation directory not found: {segmentation_dir}")
        return

    # Find all patient directories
    patient_dirs = sorted([d for d in segmentation_dir.iterdir() if d.is_dir()])

    if not patient_dirs:
        logger.error("No patient results found")
        return

    print("\nAvailable patients:")
    for i, patient_dir in enumerate(patient_dirs):
        print(f"  {i}: {patient_dir.name}")

    try:
        choice = int(input(f"\nEnter patient index (0-{len(patient_dirs) - 1}): "))
        if 0 <= choice < len(patient_dirs):
            patient_id = patient_dirs[choice].name
            visualize_patient_results(output_dir, patient_id)
        else:
            print("Invalid choice")
    except (ValueError, KeyboardInterrupt):
        print("\nVisualization cancelled")
