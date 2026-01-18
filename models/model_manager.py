"""
Model Manager for Medical Image Inference
Handles model loading, preprocessing, and inference
"""
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import io
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import time

import config

logging.basicConfig(level=config.LOG_LEVEL)
logger = logging.getLogger(__name__)


class MedicalModelWrapper:
    """
    Unified wrapper for medical imaging models with pretrained weights
    """
    
    def __init__(self, model_name: str, device: str = 'cpu'):
        """
        Initialize model wrapper
        
        Args:
            model_name: Name of the model (from MODEL_SPECS)
            device: 'cpu' or 'cuda'
        """
        self.model_name = model_name
        self.device = torch.device(device)
        self.model = None
        self.transform = None
        self.classes = []
        self.num_classes = 0
        self.architecture = ''
        
        if model_name not in config.MODEL_SPECS:
            raise ValueError(f"Unknown model: {model_name}")
        
        self._load_model()
        self._setup_preprocessing()
        logger.info(f"Loaded model: {model_name} on {device}")
    
    def _load_model(self):
        """Load pretrained model and adapt for medical classification"""
        spec = config.MODEL_SPECS[self.model_name]
        self.architecture = spec['architecture']
        self.num_classes = spec['num_classes']
        self.classes = spec['classes']
        
        # Load base architecture with pretrained weights
        if self.architecture == 'resnet50':
            self.model = models.resnet50(pretrained=spec['pretrained'])
            in_features = self.model.fc.in_features
            self.model.fc = nn.Linear(in_features, self.num_classes)
            
        elif self.architecture == 'resnet34':
            self.model = models.resnet34(pretrained=spec['pretrained'])
            in_features = self.model.fc.in_features
            self.model.fc = nn.Linear(in_features, self.num_classes)
        
        elif self.architecture == 'vit_base_patch16_224':
            self.model = models.vit_b_16(pretrained=spec['pretrained'])
            in_features = self.model.heads.head.in_features
            self.model.heads.head = nn.Linear(in_features, self.num_classes)
        
        elif self.architecture == 'swin_tiny_patch4_window7_224':
            self.model = models.swin_t(pretrained=spec['pretrained'])
            in_features = self.model.head.in_features
            self.model.head = nn.Linear(in_features, self.num_classes)
        
        elif self.architecture == 'convnext_tiny':
            self.model = models.convnext_tiny(pretrained=spec['pretrained'])
            in_features = self.model.classifier[2].in_features
            self.model.classifier[2] = nn.Linear(in_features, self.num_classes)
            
        elif self.architecture == 'densenet121':
            self.model = models.densenet121(pretrained=spec['pretrained'])
            in_features = self.model.classifier.in_features
            self.model.classifier = nn.Linear(in_features, self.num_classes)
            
        elif self.architecture == 'mobilenet_v2':
            self.model = models.mobilenet_v2(pretrained=spec['pretrained'])
            in_features = self.model.classifier[1].in_features
            self.model.classifier[1] = nn.Linear(in_features, self.num_classes)
            
        elif self.architecture == 'efficientnet_b0':
            self.model = models.efficientnet_b0(pretrained=spec['pretrained'])
            in_features = self.model.classifier[1].in_features
            self.model.classifier[1] = nn.Linear(in_features, self.num_classes)
            
        elif self.architecture == 'vgg19':
            self.model = models.vgg19(pretrained=spec['pretrained'])
            in_features = self.model.classifier[6].in_features
            self.model.classifier[6] = nn.Linear(in_features, self.num_classes)
            
        elif self.architecture == 'inception_v3':
            self.model = models.inception_v3(pretrained=spec['pretrained'])
            in_features = self.model.fc.in_features
            self.model.fc = nn.Linear(in_features, self.num_classes)
        
        elif self.architecture == 'vit_base_patch16_224':
            self.model = models.vit_b_16(pretrained=spec['pretrained'])
            in_features = self.model.heads.head.in_features
            self.model.heads.head = nn.Linear(in_features, self.num_classes)
        
        elif self.architecture == 'swin_tiny_patch4_window7_224':
            self.model = models.swin_t(pretrained=spec['pretrained'])
            in_features = self.model.head.in_features
            self.model.head = nn.Linear(in_features, self.num_classes)
        
        elif self.architecture == 'convnext_tiny':
            self.model = models.convnext_tiny(pretrained=spec['pretrained'])
            in_features = self.model.classifier[2].in_features
            self.model.classifier[2] = nn.Linear(in_features, self.num_classes)
        
        elif self.architecture == 'dinov2_vits14':
            # DINOv2 small model for diabetic retinopathy
            try:
                self.model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
                # Add classification head
                in_features = self.model.embed_dim
                self.model.head = nn.Linear(in_features, self.num_classes)
            except:
                # Fallback to ViT if DINOv2 not available
                logger.warning("DINOv2 not available, using ViT as fallback")
                self.model = models.vit_b_16(pretrained=spec['pretrained'])
                in_features = self.model.heads.head.in_features
                self.model.heads.head = nn.Linear(in_features, self.num_classes)
        
        elif self.architecture == 'siglip_so400m_patch14_384':
            # SigLIP model for bone fracture detection
            try:
                import timm
                self.model = timm.create_model('vit_so400m_patch14_siglip_384', pretrained=False, num_classes=self.num_classes)
            except:
                # Fallback to ViT if SigLIP not available
                logger.warning("SigLIP not available, using ViT as fallback")
                self.model = models.vit_b_16(pretrained=spec['pretrained'])
                in_features = self.model.heads.head.in_features
                self.model.heads.head = nn.Linear(in_features, self.num_classes)
        
        elif self.architecture == 'vit_small_patch16_224':
            # ViT Small model for pathology
            try:
                import timm
                self.model = timm.create_model('vit_small_patch16_224', pretrained=spec['pretrained'], num_classes=self.num_classes)
            except:
                # Fallback to ViT Base if ViT Small not available
                logger.warning("ViT Small not available, using ViT Base as fallback")
                self.model = models.vit_b_16(pretrained=spec['pretrained'])
                in_features = self.model.heads.head.in_features
                self.model.heads.head = nn.Linear(in_features, self.num_classes)
            
        else:
            raise ValueError(f"Unsupported architecture: {self.architecture}")
        
        # Try to load fine-tuned weights if available
        weights_dir = Path(config.BASE_DIR) / "models" / "weights"
        weights_path = weights_dir / f"{self.model_name}.pth"
        
        # Check for specific weight file first (from HuggingFace downloads)
        weight_file = None
        weight_type = None
        
        specific_weight = spec.get('weight_file')
        if specific_weight:
            specific_path = weights_dir / specific_weight
            if specific_path.exists():
                weight_file = specific_path
                weight_type = "pre-trained (HuggingFace)"
        
        # Otherwise try standard naming
        if weight_file is None:
            synthetic_weights_path = weights_dir / f"{self.model_name}_synthetic.pth"
            
            # Try production weights first, then synthetic
            if weights_path.exists():
                weight_file = weights_path
                weight_type = "fine-tuned"
            elif synthetic_weights_path.exists():
                weight_file = synthetic_weights_path
                weight_type = "synthetic (testing only)"
        
        if weight_file:
            try:
                checkpoint = torch.load(weight_file, map_location=self.device)
                
                # Handle different checkpoint formats
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                    logger.info(f"✓ Loaded {weight_type} weights from {weight_file} (val_acc: {checkpoint.get('val_acc', 'N/A')})")
                else:
                    # HuggingFace models - try strict first, then relaxed
                    try:
                        self.model.load_state_dict(checkpoint, strict=True)
                        logger.info(f"✓ Loaded {weight_type} weights from {weight_file}")
                    except RuntimeError as e:
                        logger.warning(f"⚠ Trying strict=False due to: {str(e)[:100]}")
                        self.model.load_state_dict(checkpoint, strict=False)
                        logger.info(f"✓ Loaded {weight_type} weights (partial match) from {weight_file}")

            except Exception as e:
                logger.warning(f"⚠ Could not load fine-tuned weights: {e}. Using pretrained base model.")
        else:
            logger.info(f"ℹ No fine-tuned weights found at {weights_path}. Using ImageNet pretrained base.")
        
        self.model.to(self.device)
        self.model.eval()
    
    def _setup_preprocessing(self):
        """Setup image preprocessing pipeline"""
        if self.architecture == 'inception_v3':
            # Inception requires 299x299 input
            image_size = 299
        else:
            image_size = 224
        
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def preprocess_image(self, image_bytes: bytes) -> torch.Tensor:
        """
        Preprocess image bytes for model input
        
        Args:
            image_bytes: Raw image bytes
            
        Returns:
            Preprocessed tensor
        """
        try:
            # Load image
            image = Image.open(io.BytesIO(image_bytes))
            
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Apply transforms
            tensor = self.transform(image)
            
            # Add batch dimension
            tensor = tensor.unsqueeze(0)
            
            return tensor.to(self.device)
            
        except Exception as e:
            logger.error(f"Image preprocessing error: {e}")
            raise ValueError(f"Invalid image format: {e}")
    
    @torch.no_grad()
    def predict(self, image_bytes: bytes) -> Dict:
        """
        Run inference on image
        
        Args:
            image_bytes: Raw image bytes
            
        Returns:
            Dictionary with predictions
        """
        start_time = time.time()
        
        try:
            # Preprocess
            input_tensor = self.preprocess_image(image_bytes)
            
            # Inference
            output = self.model(input_tensor)
            
            # Get probabilities
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            
            # Get top prediction
            confidence, predicted_idx = torch.max(probabilities, 0)
            predicted_class = self.classes[predicted_idx.item()]
            
            # Get all class probabilities
            all_probs = {
                self.classes[i]: float(probabilities[i].item())
                for i in range(len(self.classes))
            }
            
            inference_time = time.time() - start_time
            
            result = {
                'model': self.model_name,
                'predicted_class': predicted_class,
                'confidence': float(confidence.item()),
                'all_probabilities': all_probs,
                'inference_time': inference_time,
                'timestamp': time.time()
            }
            
            logger.info(f"Inference completed: {predicted_class} ({confidence:.3f}) in {inference_time:.3f}s")
            return result
            
        except Exception as e:
            logger.error(f"Inference error: {e}")
            raise RuntimeError(f"Inference failed: {e}")
    
    def evaluate(self, test_images: List[Tuple[bytes, int]]) -> float:
        """
        Evaluate model accuracy on test set
        
        Args:
            test_images: List of (image_bytes, label_idx) tuples
            
        Returns:
            Accuracy score
        """
        correct = 0
        total = len(test_images)
        
        for image_bytes, true_label in test_images:
            try:
                result = self.predict(image_bytes)
                predicted_class = result['predicted_class']
                predicted_idx = self.classes.index(predicted_class)
                
                if predicted_idx == true_label:
                    correct += 1
            except Exception as e:
                logger.error(f"Evaluation error: {e}")
                continue
        
        accuracy = correct / total if total > 0 else 0.0
        logger.info(f"Model {self.model_name} accuracy: {accuracy:.3f}")
        return accuracy


class ModelPool:
    """
    Pool of pre-loaded models for fast inference
    Uses lazy loading - models are loaded on first use
    """
    
    def __init__(self, device: str = 'cpu'):
        self.device = device
        self.models: Dict[str, MedicalModelWrapper] = {}
        logger.info(f"Model pool initialized with device: {device}")
        logger.info(f"Available models: {len(config.MODEL_SPECS)}")
    
    def load_model(self, model_name: str):
        """Load a specific model into memory"""
        if model_name in self.models:
            return  # Already loaded
        
        if model_name not in config.MODEL_SPECS:
            raise ValueError(f"Unknown model: {model_name}")
        
        try:
            logger.info(f"Loading {model_name} on first use...")
            self.models[model_name] = MedicalModelWrapper(model_name, self.device)
            logger.info(f"✓ Loaded {model_name} (Total loaded: {len(self.models)}/{len(config.MODEL_SPECS)})")
        except Exception as e:
            logger.error(f"Failed to load {model_name}: {e}")
            raise
    
    def get_model(self, model_name: str) -> Optional[MedicalModelWrapper]:
        """Get model from pool, loading it if necessary"""
        if model_name not in self.models:
            self.load_model(model_name)
        return self.models.get(model_name)
    
    def run_inference(self, model_name: str, image_bytes: bytes) -> Dict:
        """Run inference using pooled model"""
        model = self.get_model(model_name)
        if model is None:
            raise ValueError(f"Model {model_name} not found in pool")
        return model.predict(image_bytes)
    
    def get_loaded_count(self) -> int:
        """Get number of currently loaded models"""
        return len(self.models)
    
    def get_available_count(self) -> int:
        """Get total number of available models"""
        return len(config.MODEL_SPECS)


# Global model pool instance (initialized by workers)
_model_pool = None


def get_model_pool(device: str = 'cpu') -> ModelPool:
    """Get or create global model pool"""
    global _model_pool
    if _model_pool is None:
        _model_pool = ModelPool(device)
    return _model_pool


def run_inference_worker(request_data: Dict) -> Dict:
    """
    Worker function for ProcessPoolExecutor
    This runs in a separate process with pre-loaded models
    
    Args:
        request_data: Dictionary with 'model' and 'image' keys
        
    Returns:
        Inference result dictionary
    """
    start_time = time.time()
    try:
        model_name = request_data['model']
        image_bytes = request_data['image']
        
        # Get model from pool (creates pool if first time in this process)
        pool = get_model_pool(config.DEVICE)
        result = pool.run_inference(model_name, image_bytes)
        
        # Track latency
        latency = time.time() - start_time
        
        return {
            'success': True,
            'result': result,
            'latency': latency
        }
        
    except Exception as e:
        logger.error(f"Worker inference error: {e}")
        return {
            'success': False,
            'error': str(e),
            'latency': time.time() - start_time
        }
