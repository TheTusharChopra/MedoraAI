"""
Comprehensive test script for all 15 medical inference models
Tests model loading, inference, and performance metrics
"""
import asyncio
import time
import sys
import os
import io
from pathlib import Path
import torch
from PIL import Image
import numpy as np
from colorama import init, Fore, Style

# Fix Windows encoding for Unicode symbols
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Initialize colorama for colored terminal output
init(autoreset=True)

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config import MODEL_SPECS, MODELS_DIR, TEST_IMAGES_DIR
from models.model_manager import MedicalModelWrapper

def create_test_image(size=(224, 224)):
    """Create a synthetic test image and return as bytes"""
    # Create a more realistic test image with some variation
    img_array = np.random.randint(100, 200, (*size, 3), dtype=np.uint8)
    # Add some pattern
    for i in range(0, size[0], 20):
        end_i = min(i + 10, size[0])
        img_array[i:end_i, :] = np.random.randint(150, 255, (end_i - i, size[1], 3), dtype=np.uint8)
    
    # Convert to PIL Image then to bytes
    img = Image.fromarray(img_array)
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='PNG')
    img_byte_arr.seek(0)
    return img_byte_arr.read()

def print_header(text):
    """Print a formatted header"""
    print(f"\n{Fore.CYAN}{'='*80}")
    print(f"{Fore.CYAN}{text.center(80)}")
    print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}\n")

def print_model_header(model_name, index, total):
    """Print model test header"""
    print(f"\n{Fore.YELLOW}{'─'*80}")
    print(f"{Fore.YELLOW}[{index}/{total}] Testing: {model_name}")
    print(f"{Fore.YELLOW}{'─'*80}{Style.RESET_ALL}")

def print_success(message):
    """Print success message"""
    print(f"{Fore.GREEN}✓ {message}{Style.RESET_ALL}")

def print_error(message):
    """Print error message"""
    print(f"{Fore.RED}✗ {message}{Style.RESET_ALL}")

def print_warning(message):
    """Print warning message"""
    print(f"{Fore.YELLOW}⚠ {message}{Style.RESET_ALL}")

def print_info(message):
    """Print info message"""
    print(f"{Fore.BLUE}ℹ {message}{Style.RESET_ALL}")

async def test_model(model_name, spec, test_image):
    """Test a single model"""
    results = {
        'model_name': model_name,
        'success': False,
        'load_time': 0,
        'inference_time': 0,
        'prediction': None,
        'confidence': 0,
        'weight_type': 'unknown',
        'architecture': spec['architecture'],
        'num_classes': spec['num_classes'],
        'error': None
    }
    
    try:
        # Load model and measure time
        print_info(f"Architecture: {spec['architecture']} ({spec['num_classes']} classes)")
        print_info(f"Loading model...")
        
        load_start = time.time()
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = MedicalModelWrapper(model_name, device=device)
        load_time = time.time() - load_start
        results['load_time'] = load_time
        
        # Determine weight type
        weight_file = spec.get('weight_file')
        if weight_file:
            weight_path = MODELS_DIR / weight_file
            if weight_path.exists():
                if 'vit' in weight_file or 'swin' in weight_file or 'convnext' in weight_file:
                    results['weight_type'] = 'HuggingFace (Real Medical)'
                    print_success(f"Loaded in {load_time:.2f}s - Using REAL medical AI weights")
                else:
                    results['weight_type'] = 'Production'
                    print_success(f"Loaded in {load_time:.2f}s - Using production weights")
        else:
            # Check for synthetic or pretrained
            synthetic_path = MODELS_DIR / f"{model_name}_synthetic.pth"
            production_path = MODELS_DIR / f"{model_name}.pth"
            
            if production_path.exists() and production_path.stat().st_size > 1024*1024:
                results['weight_type'] = 'Production'
                print_success(f"Loaded in {load_time:.2f}s - Using production weights")
            elif synthetic_path.exists():
                results['weight_type'] = 'Synthetic'
                print_warning(f"Loaded in {load_time:.2f}s - Using synthetic weights (untrained)")
            else:
                results['weight_type'] = 'ImageNet Pretrained'
                print_warning(f"Loaded in {load_time:.2f}s - Using ImageNet pretrained (not medical)")
        
        # Run inference
        print_info(f"Running inference...")
        inference_start = time.time()
        result = model.predict(test_image)
        # Handle both sync and async returns
        if asyncio.iscoroutine(result):
            result = await result
        inference_time = time.time() - inference_start
        
        # Extract from result dict
        prediction = result['predicted_class']
        confidence = result['confidence']
        results['inference_time'] = result['inference_time']
        results['prediction'] = prediction
        results['confidence'] = confidence
        results['success'] = True
        
        # Print results with color coding based on confidence
        if confidence >= 0.8:
            print_success(f"Prediction: {prediction} (Confidence: {confidence:.1%}) in {inference_time:.3f}s")
        elif confidence >= 0.5:
            print_info(f"Prediction: {prediction} (Confidence: {confidence:.1%}) in {inference_time:.3f}s")
        else:
            print_warning(f"Prediction: {prediction} (Confidence: {confidence:.1%}) in {inference_time:.3f}s - Low confidence")
            
    except Exception as e:
        results['error'] = str(e)
        print_error(f"Failed: {str(e)}")
    
    return results

async def main():
    """Run comprehensive tests on all models"""
    print_header("MEDICAL INFERENCE SERVER - COMPREHENSIVE MODEL TEST")
    
    # System info
    print_info(f"PyTorch Version: {torch.__version__}")
    print_info(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print_info(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    print_info(f"Models Directory: {MODELS_DIR}")
    print_info(f"Total Models to Test: {len(MODEL_SPECS)}")
    
    # Create test image
    print_info("Creating synthetic test image...")
    test_image = create_test_image()
    
    # Test all models
    results = []
    total_models = len(MODEL_SPECS)
    
    for idx, (model_name, spec) in enumerate(MODEL_SPECS.items(), 1):
        print_model_header(model_name, idx, total_models)
        result = await test_model(model_name, spec, test_image)
        results.append(result)
        
        # Small delay to prevent resource contention
        await asyncio.sleep(0.5)
    
    # Print summary
    print_header("TEST SUMMARY")
    
    successful = [r for r in results if r['success']]
    failed = [r for r in results if not r['success']]
    
    print(f"\n{Fore.CYAN}Overall Results:{Style.RESET_ALL}")
    print(f"  Total Models:    {total_models}")
    print_success(f"Successful:      {len(successful)}")
    if failed:
        print_error(f"Failed:          {len(failed)}")
    
    # Weight type breakdown
    print(f"\n{Fore.CYAN}Weight Types:{Style.RESET_ALL}")
    weight_types = {}
    for r in successful:
        wt = r['weight_type']
        weight_types[wt] = weight_types.get(wt, 0) + 1
    
    for wt, count in sorted(weight_types.items(), key=lambda x: x[1], reverse=True):
        if 'HuggingFace' in wt or 'Real' in wt:
            print_success(f"{wt}: {count} models")
        elif 'Production' in wt:
            print_info(f"{wt}: {count} models")
        else:
            print_warning(f"{wt}: {count} models")
    
    # Performance metrics
    if successful:
        print(f"\n{Fore.CYAN}Performance Metrics:{Style.RESET_ALL}")
        avg_load = sum(r['load_time'] for r in successful) / len(successful)
        avg_inference = sum(r['inference_time'] for r in successful) / len(successful)
        avg_confidence = sum(r['confidence'] for r in successful) / len(successful)
        
        print(f"  Avg Load Time:       {avg_load:.3f}s")
        print(f"  Avg Inference Time:  {avg_inference:.3f}s")
        print(f"  Avg Confidence:      {avg_confidence:.1%}")
        
        max_load = max(r['load_time'] for r in successful)
        max_inference = max(r['inference_time'] for r in successful)
        print(f"  Max Load Time:       {max_load:.3f}s")
        print(f"  Max Inference Time:  {max_inference:.3f}s")
    
    # Detailed results table
    print(f"\n{Fore.CYAN}Detailed Results:{Style.RESET_ALL}\n")
    print(f"{'Model':<30} {'Weight Type':<25} {'Load(s)':<10} {'Infer(s)':<10} {'Conf':<8} {'Status'}")
    print("─" * 100)
    
    for r in results:
        status = "✓" if r['success'] else "✗"
        color = Fore.GREEN if r['success'] else Fore.RED
        
        # Color code weight types
        wt = r['weight_type']
        if 'HuggingFace' in wt or 'Real' in wt:
            wt_color = Fore.GREEN
        elif 'Production' in wt:
            wt_color = Fore.BLUE
        else:
            wt_color = Fore.YELLOW
        
        # Color code confidence
        conf = r['confidence']
        if conf >= 0.8:
            conf_color = Fore.GREEN
        elif conf >= 0.5:
            conf_color = Fore.BLUE
        else:
            conf_color = Fore.YELLOW
        
        print(f"{r['model_name']:<30} {wt_color}{wt:<25}{Style.RESET_ALL} "
              f"{r['load_time']:<10.3f} {r['inference_time']:<10.3f} "
              f"{conf_color}{conf:<8.1%}{Style.RESET_ALL} {color}{status}{Style.RESET_ALL}")
    
    # Failed models details
    if failed:
        print(f"\n{Fore.RED}Failed Models:{Style.RESET_ALL}\n")
        for r in failed:
            print(f"  • {r['model_name']}: {r['error']}")
    
    # Recommendations
    print(f"\n{Fore.CYAN}Recommendations:{Style.RESET_ALL}\n")
    
    real_medical = [r for r in successful if 'HuggingFace' in r['weight_type'] or 'Real' in r['weight_type']]
    need_training = [r for r in successful if 'Synthetic' in r['weight_type'] or 'ImageNet' in r['weight_type']]
    
    if real_medical:
        print_success(f"{len(real_medical)} models have REAL medical AI training:")
        for r in real_medical:
            print(f"    • {r['model_name']} - {r['confidence']:.1%} confidence")
    
    if need_training:
        print_warning(f"\n{len(need_training)} models need real medical training:")
        for r in need_training[:5]:  # Show first 5
            print(f"    • {r['model_name']} - Currently using {r['weight_type']}")
        if len(need_training) > 5:
            print(f"    • ... and {len(need_training) - 5} more")
        
        print(f"\n{Fore.YELLOW}To improve these models:{Style.RESET_ALL}")
        print("  1. Search HuggingFace for more pre-trained medical models")
        print("  2. Train on medical datasets (see TRAINING_GUIDE.md)")
        print("  3. Use transfer learning from existing medical models")
    
    print(f"\n{Fore.GREEN}{'='*80}")
    print(f"{Fore.GREEN}Testing Complete!")
    print(f"{Fore.GREEN}{'='*80}{Style.RESET_ALL}\n")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}Test interrupted by user{Style.RESET_ALL}")
    except Exception as e:
        print(f"\n{Fore.RED}Fatal error: {e}{Style.RESET_ALL}")
        sys.exit(1)
