"""
Visualization Module for nnU-Net Inference Results

This module provides interactive visualization of preprocessed images and
segmentation predictions.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.widgets import Slider, TextBox
import nibabel as nib
from pathlib import Path
from typing import Optional, Tuple
import logging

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

    def show_results(self):
        """
        Show interactive visualization of all results
        """
        if not self.image_files:
            logger.error("No preprocessed images found")
            return

        # Load all images
        images_list = []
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

            # Load images
            src_image = self.load_nifti(img_file)
            pred_image = self.load_nifti(pred_file)

            if src_image.shape != pred_image.shape:
                logger.warning(f"Shape mismatch: {img_file.name} vs {pred_file.name}")
                continue

            images_list.append({
                'source': src_image,
                'prediction': pred_image,
                'name': img_file.stem.replace('_0000.nii', '')
            })

        if not images_list:
            logger.error("No valid image-prediction pairs found")
            return

        # Stack images
        source_images = np.stack([item['source'] for item in images_list])
        predicted_images = np.stack([item['prediction'] for item in images_list])
        names = [item['name'] for item in images_list]

        # Create interactive plot
        self._create_interactive_plot(source_images, predicted_images, names)

    def _create_interactive_plot(
        self,
        source_images: np.ndarray,
        predicted_images: np.ndarray,
        names: list
    ):
        """
        Create interactive matplotlib plot

        Args:
            source_images: Array of source images (n_series, x, y, z)
            predicted_images: Array of predictions (n_series, x, y, z)
            names: List of series names
        """
        num_series = source_images.shape[0]

        # Transpose to get (n_series, z, y, x) for easier slicing
        source_images = np.transpose(source_images, (0, 3, 2, 1))
        predicted_images = np.transpose(predicted_images, (0, 3, 2, 1))

        num_slices = source_images.shape[1]

        # Initial state
        series_idx = 0
        slice_idx = num_slices // 2
        state = {'series_idx': series_idx, 'slice_idx': slice_idx}

        # Normalization
        norm = mcolors.Normalize(
            vmin=np.percentile(source_images[series_idx, slice_idx], 1),
            vmax=np.percentile(source_images[series_idx, slice_idx], 99)
        )
        mask_norm = mcolors.Normalize(vmin=0, vmax=1)

        # Create figure
        fig, axes = plt.subplots(3, 1, figsize=(15, 12))
        fig.suptitle(f'Patient: {self.patient_id}', fontsize=16, fontweight='bold')

        # Plot initial images
        im_input = axes[0].imshow(
            source_images[series_idx, slice_idx],
            norm=norm,
            cmap='gray',
            interpolation='nearest'
        )

        im_overlay_input = axes[1].imshow(
            source_images[series_idx, slice_idx],
            norm=norm,
            cmap='gray',
            interpolation='nearest'
        )
        im_overlay_pred = axes[1].imshow(
            predicted_images[series_idx, slice_idx],
            norm=mask_norm,
            alpha=0.5,
            cmap='Reds',
            interpolation='nearest'
        )

        im_pred = axes[2].imshow(
            predicted_images[series_idx, slice_idx],
            cmap='Reds',
            norm=mask_norm,
            interpolation='nearest'
        )

        # Set titles
        axes[0].set_title(f'Original Image (Series={series_idx}: {names[series_idx]}, Slice={slice_idx}/{num_slices})')
        axes[1].set_title('Overlay: Image + Segmentation')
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
            state['slice_idx'] = int(slider.val)
            slice_idx = state['slice_idx']
            series_idx = state['series_idx']

            # Update normalization for current slice
            norm_updated = mcolors.Normalize(
                vmin=np.percentile(source_images[series_idx, slice_idx], 1),
                vmax=np.percentile(source_images[series_idx, slice_idx], 99)
            )

            im_input.set_data(source_images[series_idx, slice_idx])
            im_input.set_norm(norm_updated)

            im_overlay_input.set_data(source_images[series_idx, slice_idx])
            im_overlay_input.set_norm(norm_updated)

            im_overlay_pred.set_data(predicted_images[series_idx, slice_idx])
            im_pred.set_data(predicted_images[series_idx, slice_idx])

            axes[0].set_title(f'Original Image (Series={series_idx}: {names[series_idx]}, Slice={slice_idx}/{num_slices})')

            fig.canvas.draw_idle()

        slider.on_changed(update)

        # Series selector (if multiple series)
        if num_series > 1:
            ax_series_textbox = plt.axes([0.4, 0.92, 0.15, 0.03])
            text_box_series = TextBox(ax_series_textbox, 'Series Index:', initial='0')

            def on_series_submit(text):
                try:
                    series_idx = int(text)
                    if series_idx < 0 or series_idx >= num_series:
                        print(f"Invalid series index: {series_idx}. Please enter 0-{num_series - 1}.")
                        return

                    state['series_idx'] = series_idx

                    # Reset slice to middle
                    state['slice_idx'] = num_slices // 2
                    slider.set_val(state['slice_idx'])

                    update(slider.val)

                except ValueError:
                    print("Please enter a valid integer.")

            text_box_series.on_submit(on_series_submit)

            # Add series info text
            series_info = f"Available series (0-{num_series - 1}):\n"
            for i, name in enumerate(names):
                series_info += f"  {i}: {name}\n"

            fig.text(0.02, 0.95, series_info, fontsize=8, verticalalignment='top',
                    family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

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
