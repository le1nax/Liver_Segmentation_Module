"""
nnU-Net Model Architecture and Predictor Module

This module handles nnU-Net model initialization and configuration.
"""

import logging
import torch
from pathlib import Path
from typing import Optional, List, Union
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

logger = logging.getLogger(__name__)


class NNUNetModel:
    """nnU-Net model wrapper for liver segmentation"""

    def __init__(
        self,
        model_dir: str,
        trainer_class_name: str = "nnUNetTrainer__nnUNetResEncUNetXLPlans__3d_fullres",
        fold: Optional[int] = None,
        checkpoint_name: str = "checkpoint_final.pth",
        device: Union[str, torch.device] = "cuda",
        tile_step_size: float = 0.5,
        use_gaussian: bool = True,
        use_mirroring: bool = True
    ):
        """
        Initialize nnU-Net model

        Args:
            model_dir: Full path to the specific model configuration directory
                      (e.g., /path/to/nnUNet_results/Dataset043_LiverMriDichotomeFinal/nnUNetTrainer__nnUNetResEncUNetXLPlans__3d_fullres)
            trainer_class_name: Name of trainer configuration (for logging purposes)
            fold: Specific fold to use, or None for ensemble
            checkpoint_name: Checkpoint filename to use (default: checkpoint_final.pth)
            device: Device to use for inference - 'cuda', 'cpu', or torch.device (default: cuda)
            tile_step_size: Step size for sliding window inference (default: 0.5)
            use_gaussian: Whether to use gaussian importance weighting (default: True)
            use_mirroring: Whether to use test-time augmentation with mirroring (default: True)
        """
        self.model_dir = Path(model_dir)
        self.trainer_class_name = trainer_class_name
        self.fold = fold
        self.checkpoint_name = checkpoint_name

        # Convert device string to torch.device if needed
        if isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device

        self.tile_step_size = tile_step_size
        self.use_gaussian = use_gaussian
        self.use_mirroring = use_mirroring

        # Initialize predictor
        self.predictor = None
        self._initialize_predictor()

    def _initialize_predictor(self):
        """Initialize the nnU-Net predictor"""
        logger.info("Initializing nnU-Net predictor...")
        logger.info(f"Model directory: {self.model_dir}")
        logger.info(f"Trainer: {self.trainer_class_name}")
        logger.info(f"Fold(s): {'all (ensemble)' if self.fold is None else self.fold}")
        logger.info(f"Device: {self.device}")
        logger.info(f"Tile step size: {self.tile_step_size}")
        logger.info(f"Use mirroring (TTA): {self.use_mirroring}")

        try:
            self.predictor = nnUNetPredictor(
                tile_step_size=self.tile_step_size,
                use_gaussian=self.use_gaussian,
                use_mirroring=self.use_mirroring,
                perform_everything_on_device=True,
                device=self.device,
                verbose=False,
                verbose_preprocessing=False,
                allow_tqdm=True
            )

            # Initialize from trained model folder
            # Determine which folds to use
            if self.fold is not None:
                use_folds = (self.fold,)
            else:
                # For ensemble, detect available folds
                available_folds = []
                for i in range(10):  # Check up to fold_9
                    fold_dir = self.model_dir / f"fold_{i}"
                    if fold_dir.exists():
                        available_folds.append(i)

                if not available_folds:
                    raise ValueError(f"No fold directories found in {self.model_dir}")

                use_folds = tuple(available_folds)
                logger.info(f"Using folds for ensemble: {use_folds}")

            self.predictor.initialize_from_trained_model_folder(
                str(self.model_dir),
                use_folds=use_folds,
                checkpoint_name=self.checkpoint_name,
            )

            logger.info("Predictor initialized successfully")

        except Exception as e:
            logger.error(f"Error initializing predictor: {e}")
            raise

    def predict_from_files(
        self,
        input_files: List[List[str]],
        output_files: List[str],
        save_probabilities: bool = False,
        overwrite: bool = True,
        num_processes_preprocessing: int = 2,
        num_processes_segmentation_export: int = 2
    ):
        """
        Run prediction on a list of files

        Args:
            input_files: List of input file lists (for multi-channel, each item is a list of paths)
            output_files: List of output file paths
            save_probabilities: Whether to save probability maps
            overwrite: Whether to overwrite existing files
            num_processes_preprocessing: Number of processes for preprocessing
            num_processes_segmentation_export: Number of processes for segmentation export
        """
        self.predictor.predict_from_files(
            input_files,
            output_files,
            save_probabilities=save_probabilities,
            overwrite=overwrite,
            num_processes_preprocessing=num_processes_preprocessing,
            num_processes_segmentation_export=num_processes_segmentation_export,
            folder_with_segs_from_prev_stage=None,
            num_parts=1,
            part_id=0
        )

    def get_model_info(self) -> dict:
        """
        Get information about the loaded model

        Returns:
            Dictionary with model information
        """
        return {
            'model_dir': str(self.model_dir),
            'trainer': self.trainer_class_name,
            'fold': 'ensemble' if self.fold is None else self.fold,
            'device': str(self.device),
            'tile_step_size': self.tile_step_size,
            'use_gaussian': self.use_gaussian,
            'use_mirroring': self.use_mirroring,
            'checkpoint': self.checkpoint_name
        }


class ModelConfig:
    """Configuration class for model parameters"""

    # Default configuration for Dataset043_LiverMriDichotomeFinal
    DEFAULT_MODEL_DIR = "/home/dgeiger/work/scratch/WB/nnUNet_results/Dataset043_LiverMriDichotomeFinal/nnUNetTrainer__nnUNetResEncUNetXLPlans__3d_fullres"
    DEFAULT_TRAINER = "nnUNetTrainer__nnUNetResEncUNetXLPlans__3d_fullres"
    DEFAULT_CHECKPOINT = "checkpoint_final.pth"

    @staticmethod
    def create_default_config(
        model_dir: Optional[str] = None,
        fold: Optional[int] = None,
        device: str = "cuda"
    ) -> dict:
        """
        Create default model configuration

        Args:
            model_dir: Model directory (uses default if None)
            fold: Fold number (uses ensemble if None)
            device: Device to use

        Returns:
            Configuration dictionary
        """
        return {
            'model_dir': model_dir or ModelConfig.DEFAULT_MODEL_DIR,
            'trainer_class_name': ModelConfig.DEFAULT_TRAINER,
            'fold': fold,
            'checkpoint_name': ModelConfig.DEFAULT_CHECKPOINT,
            'device': device,
            'tile_step_size': 0.5,
            'use_gaussian': True,
            'use_mirroring': True
        }
