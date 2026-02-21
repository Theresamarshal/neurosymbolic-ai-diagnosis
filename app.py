"""
Complete Flask App for Swin Transformer Integration
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import numpy as np
import base64
import io
import os

app = Flask(__name__)
CORS(app)

class BrainClassifier:
    def __init__(self):
        self.model = None
        self.device = torch.device('cpu')
        print(f"Using device: {self.device}")
        self.load_model()
    
    def load_model(self):
        try:
            print("Loading Swin Transformer model...")
            from models.swin_4class_model import SwinBased4ClassBrainClassifier
            
            print("Creating model instance...")
            self.model = SwinBased4ClassBrainClassifier(
                feat_dim=512,
                dropout=0.2,
                embed_dim=48
            ).to(self.device)
            
            print("Model created, loading checkpoint...")
            # Load trained weights
            ckpt_path = "C:\\Users\\ebins\\Downloads\\checkpoint_best.pth"
            if os.path.exists(ckpt_path):
                ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                self.model.load_state_dict(ckpt["model_state_dict"])
                print("Model weights loaded successfully")
            else:
                print("Warning: No checkpoint found, using random weights")
            
            self.model.eval()
            print("Model loaded and ready")
            return True
            
        except Exception as e:
            print(f"Error loading model: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def predict(self, t1=None, flair=None, dwi=None):
        """Make prediction using exact same logic as your test script"""
        try:
            with torch.no_grad():
                class_names = ['Healthy', 'Alzheimers', 'MS', 'Stroke']
                ALZ = 1
                MS = 2
                STROKE = 3
                
                goto_output = False
                
                # If T1 is uploaded, use BOTH synthseg and swin transformer
                if t1 is not None:
                    print("T1 detected, calling both synthseg and swin transformer...")
                    try:
                        # Import synthseg model (assuming it's in the same directory)
                        import sys
                        sys.path.append('C:/Users/ebins/synthSeg')
                        from synthseg_model import predict_synthseg
                        
                        # Convert T1 tensor to numpy for synthseg
                        t1_numpy = t1.cpu().numpy()
                        
                        # Call synthseg model for segmentation
                        synthseg_result = predict_synthseg(t1_numpy)
                        
                        # Call swin transformer for classification
                        swin_logits = self.model(t1=t1, flair=None, dwi=None)
                        swin_probs = torch.softmax(swin_logits, dim=1)
                        
                        # Use swin transformer for classification
                        pred_class = swin_logits.argmax(dim=1).item()
                        confidence = swin_probs.max().item()
                        
                        class_names = ['Healthy', 'Alzheimers', 'MS', 'Stroke']
                        final_class = class_names[pred_class]
                        
                        final_probs = {
                            'healthy': float(swin_probs[0][0]),
                            'alzheimers': float(swin_probs[0][1]),
                            'multiple_sclerosis': float(swin_probs[0][2]),
                            'stroke': float(swin_probs[0][3])
                        }
                        
                        # Include segmentation results
                        segmentation_info = {
                            'prediction': synthseg_result.get('prediction', 'Unknown'),
                            'confidence': synthseg_result.get('confidence', 0.5),
                            'probabilities': synthseg_result.get('probabilities', {})
                        }
                        
                        goto_output = True
                        print(f"T1 analysis - Classification: {final_class} ({confidence:.4f}), Segmentation: {segmentation_info['prediction']}")
                        
                    except Exception as e:
                        print(f"Combined T1 analysis failed: {e}, falling back to Swin Transformer only")
                        # Fallback to swin transformer only if combined approach fails
                        pass
                
                # 1️⃣ Stroke (DWI only)
                if not goto_output and dwi is not None:
                    logits = self.model(t1=None, flair=None, dwi=dwi)
                    probs = torch.softmax(logits, dim=1)
                    if probs[0, STROKE] > 0.7:
                        final_class = "Stroke"
                        final_probs = {
                            'healthy': float(probs[0][0]),
                            'alzheimers': float(probs[0][1]),
                            'multiple_sclerosis': float(probs[0][2]),
                            'stroke': float(probs[0][3])
                        }
                        confidence = probs[0, STROKE].item()
                        goto_output = True
                        print(f"Stroke detected with confidence: {confidence:.4f}")
                
                # 2️⃣ MS (FLAIR only)
                if not goto_output and flair is not None:
                    logits = self.model(t1=None, flair=flair, dwi=None)
                    probs = torch.softmax(logits, dim=1)
                    if probs[0, MS] > 0.7:
                        final_class = "Multiple Sclerosis"
                        final_probs = {
                            'healthy': float(probs[0][0]),
                            'alzheimers': float(probs[0][1]),
                            'multiple_sclerosis': float(probs[0][2]),
                            'stroke': float(probs[0][3])
                        }
                        confidence = probs[0, MS].item()
                        goto_output = True
                        print(f"MS detected with confidence: {confidence:.4f}")
                
                # 3️⃣ Alzheimer's (T1 ONLY) - only if synthseg wasn't used
                if not goto_output and t1 is not None:
                    logits = self.model(t1=t1, flair=None, dwi=None)
                    probs = torch.softmax(logits, dim=1)
                    if probs[0, ALZ] > 0.6:
                        final_class = "Alzheimer's"
                        final_probs = {
                            'healthy': float(probs[0][0]),
                            'alzheimers': float(probs[0][1]),
                            'multiple_sclerosis': float(probs[0][2]),
                            'stroke': float(probs[0][3])
                        }
                        confidence = probs[0, ALZ].item()
                        goto_output = True
                        print(f"Alzheimer's detected with confidence: {confidence:.4f}")
                
                # 4️⃣ Fusion fallback
                if not goto_output:
                    logits = self.model(t1=t1, flair=flair, dwi=dwi)
                    probs = torch.softmax(logits, dim=1)
                    pred = probs.argmax(dim=1).item()
                    final_class = class_names[pred]
                    final_probs = {
                        'healthy': float(probs[0][0]),
                        'alzheimers': float(probs[0][1]),
                        'multiple_sclerosis': float(probs[0][2]),
                        'stroke': float(probs[0][3])
                    }
                    confidence = probs.max().item()
                    print(f"Fusion prediction: {final_class} with confidence: {confidence:.4f}")
                
                return {
                    'prediction': final_class,
                    'confidence': float(confidence),
                    'probabilities': final_probs,
                    'model_used': 'combined_swin_synthseg' if t1 is not None and goto_output else 'swin_transformer',
                    'segmentation': segmentation_info if t1 is not None and goto_output else None
                }
        except Exception as e:
            return {'error': f'Prediction failed: {str(e)}'}

# Initialize model
classifier = BrainClassifier()

def pad_or_crop_3d(img, target_shape=(192, 192, 96)):
    """Pad or crop 3D image to target shape - exact same as your test script"""
    d, h, w = img.shape
    td, th, tw = target_shape

    # Pad if smaller
    pd1 = max((td - d) // 2, 0)
    ph1 = max((th - h) // 2, 0)
    pw1 = max((tw - w) // 2, 0)

    pd2 = max(td - d - pd1, 0)
    ph2 = max(th - h - ph1, 0)
    pw2 = max(tw - w - pw1, 0)

    img = np.pad(
        img,
        ((pd1, pd2), (ph1, ph2), (pw1, pw2)),
        mode="constant"
    )

    # Crop if larger
    d, h, w = img.shape
    sd = (d - td) // 2
    sh = (h - th) // 2
    sw = (w - tw) // 2

    return img[
        sd:sd + td,
        sh:sh + th,
        sw:sw + tw
    ]

def preprocess_image(file_data):
    """Preprocess uploaded image - exact same as your test script"""
    try:
        print(f"Starting preprocessing...")
        
        # Decode base64
        if ',' in file_data:
            image_data = base64.b64decode(file_data.split(',')[1])
        else:
            image_data = base64.b64decode(file_data)
        
        # Load numpy array
        img = np.load(io.BytesIO(image_data), allow_pickle=True).astype(np.float32)
        print(f"Loaded array shape: {img.shape}")
        
        # Ensure 3D (D,H,W) - exact same as your script
        if img.ndim == 4:
            img = img[0]   # take first volume if needed
        
        # Normalize - exact same as your script
        nonzero = img[img > 0]
        if len(nonzero) > 0:
            p1, p99 = np.percentile(nonzero, [1, 99])
            img = np.clip(img, p1, p99)
        
        img = (img - img.min()) / (img.max() - img.min() + 1e-6)
        
        # Fix size while still 3D - exact same as your script
        img = pad_or_crop_3d(img, (192, 192, 96))
        
        # Now add batch + channel dims - exact same as your script
        img = img[np.newaxis, np.newaxis, ...]  # [1, 1, D, H, W]
        
        # Convert to tensor
        tensor = torch.from_numpy(img).float().to(classifier.device)
        print(f"Final tensor shape: {tensor.shape}")
        
        return tensor
        
    except Exception as e:
        print(f"Preprocessing error: {e}")
        import traceback
        traceback.print_exc()
        return None

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': classifier.model is not None,
        'device': str(classifier.device)
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        if not data or 'files' not in data:
            return jsonify({'error': 'No files provided'}), 400
        
        files = data['files']
        
        # Preprocess each modality
        tensors = {}
        for modality in ['t1', 'flair', 'dwi']:
            if modality in files and files[modality]:
                tensor = preprocess_image(files[modality])
                if tensor is not None:
                    tensors[modality] = tensor
        
        if not tensors:
            return jsonify({'error': 'No valid files processed'}), 400
        
        print(f"Processed modalities: {list(tensors.keys())}")
        
        # Make prediction with exact same logic as your test script
        result = classifier.predict(
            t1=tensors.get('t1'),
            flair=tensors.get('flair'), 
            dwi=tensors.get('dwi')
        )
        
        if 'error' in result:
            return jsonify(result), 500
        
        return jsonify(result)
        
    except Exception as e:
        print(f"API Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("Starting Brain Classification API...")
    app.run(host='0.0.0.0', port=5000, debug=False)
