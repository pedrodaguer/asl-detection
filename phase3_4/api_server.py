from flask import Flask, request, jsonify
import pickle
import numpy as np
import pandas as pd
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Global variables for model components
model_data = None
scaler = None
label_encoder = None

def load_models(model_path, scaler_path, encoder_path):
    """Load trained model, scaler, and label encoder from separate pickle files"""
    global model_data, scaler, label_encoder
    try:
        # Load model
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        logger.info(f"✓ Model loaded successfully from {model_path}")
        logger.info(f"  Model type: {type(model_data).__name__}")

        # Load scaler
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        logger.info(f"✓ Scaler loaded successfully from {scaler_path}")
        logger.info(f"  Scaler type: {type(scaler).__name__}")

        # Check scaler features
        if hasattr(scaler, 'n_features_in_'):
            logger.info(f"  Scaler expects {scaler.n_features_in_} features")

        # Load label encoder
        with open(encoder_path, 'rb') as f:
            label_encoder = pickle.load(f)
        logger.info(f"✓ Label encoder loaded successfully from {encoder_path}")
        logger.info(f"  Encoder type: {type(label_encoder).__name__}")

        # Log classes
        if hasattr(label_encoder, 'classes_'):
            logger.info(f"  Classes: {label_encoder.classes_}")
        elif hasattr(model_data, 'classes_'):
            logger.info(f"  Classes: {model_data.classes_}")

        return True

    except FileNotFoundError as e:
        logger.error(f"File not found: {str(e)}")
        return False
    except Exception as e:
        logger.error(f"Error loading models: {str(e)}")
        return False

def validate_landmarks(landmarks_dict):
    """Validate that all required landmark features are present"""
    required_landmarks = [
        'THUMB_CMC', 'THUMB_MCP', 'THUMB_IP', 'THUMB_TIP',
        'INDEX_FINGER_MCP', 'INDEX_FINGER_PIP', 'INDEX_FINGER_DIP', 'INDEX_FINGER_TIP',
        'MIDDLE_FINGER_MCP', 'MIDDLE_FINGER_PIP', 'MIDDLE_FINGER_DIP', 'MIDDLE_FINGER_TIP',
        'RING_FINGER_MCP', 'RING_FINGER_PIP', 'RING_FINGER_DIP', 'RING_FINGER_TIP',
        'PINKY_MCP', 'PINKY_PIP', 'PINKY_DIP', 'PINKY_TIP'
    ]

    for landmark in required_landmarks:
        if f'{landmark}_x' not in landmarks_dict or f'{landmark}_y' not in landmarks_dict:
            return False, f"Missing landmark: {landmark}"

    if 'WRIST_x' not in landmarks_dict or 'WRIST_y' not in landmarks_dict:
        return False, "Missing WRIST coordinates"

    return True, "Valid"

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    models_loaded = model_data is not None and scaler is not None and label_encoder is not None
    return jsonify({
        'status': 'healthy' if models_loaded else 'unhealthy',
        'model_loaded': model_data is not None,
        'scaler_loaded': scaler is not None,
        'label_encoder_loaded': label_encoder is not None,
        'timestamp': datetime.now().isoformat()
    }), 200 if models_loaded else 503

@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict hand gesture from landmarks

    Expected JSON format:
    {
        'landmarks': {
            'hand': 'Right',
            'WRIST_x': 0.5, 'WRIST_y': 0.3, 'WRIST_z': -0.1,
            'THUMB_CMC_x': ..., 'THUMB_CMC_y': ..., 'THUMB_CMC_z': ...,
            ...
        }
    }
    """
    try:
        # Check if models are loaded
        if model_data is None or scaler is None or label_encoder is None:
            return jsonify({
                'error': 'Models not loaded',
                'status': 'error'
            }), 503

        # Parse request JSON
        data = request.get_json()

        if 'landmarks' not in data:
            return jsonify({
                'error': 'Missing "landmarks" field in request',
                'status': 'error'
            }), 400

        landmarks_dict = data['landmarks']

        # Validate landmarks
        is_valid, validation_msg = validate_landmarks(landmarks_dict)
        if not is_valid:
            return jsonify({
                'error': f'Invalid landmarks: {validation_msg}',
                'status': 'error'
            }), 400

        # Normalize landmarks
        # First, drop any Z columns to mirror training preprocessing
        # Work with a single-row DataFrame to apply the same feature-engineering as training
        try:
            df_raw = pd.DataFrame([landmarks_dict])
        except Exception:
            return jsonify({'error': 'Invalid landmarks format', 'status': 'error'}), 400

        # Drop any Z-axis columns if present
        z_cols = [c for c in df_raw.columns if c.endswith('_z')]
        if z_cols:
            df_raw = df_raw.drop(columns=z_cols)

        # Ensure WRIST_x and WRIST_y exist
        if 'WRIST_x' not in df_raw.columns or 'WRIST_y' not in df_raw.columns:
            return jsonify({'error': 'Missing WRIST coordinates after dropping Z', 'status': 'error'}), 400

        # Apply same normalization used during training: subtract WRIST_x/WRIST_y from all X/Y coords
        df_normalized = df_raw.copy()
        x_columns = [col for col in df_raw.columns if col.endswith('_x') and col != 'WRIST_x']
        y_columns = [col for col in df_raw.columns if col.endswith('_y') and col != 'WRIST_y']

        for col in x_columns:
            df_normalized[col] = df_normalized[col] - df_normalized['WRIST_x']
        for col in y_columns:
            df_normalized[col] = df_normalized[col] - df_normalized['WRIST_y']

        # Drop WRIST coordinates and any image_path column to match training features
        drop_cols = ['WRIST_x', 'WRIST_y']
        if 'image_path' in df_normalized.columns:
            drop_cols.append('image_path')
        df_normalized = df_normalized.drop(columns=drop_cols, errors='ignore')

        # Convert back to a flat dict for downstream code when necessary
        normalized_landmarks = df_normalized.iloc[0].to_dict()

        # Keep original handedness string for logging/response; also expose numeric mapping (Left=0, Right=1)
        hand_str = landmarks_dict.get('hand', 'Unknown')
        if isinstance(hand_str, str):
            hand_lower = hand_str.lower()
            if hand_lower.startswith('r'):
                hand_numeric = 1
            elif hand_lower.startswith('l'):
                hand_numeric = 0
            else:
                hand_numeric = None
        else:
            hand_numeric = None

        normalized_landmarks['hand'] = hand_str
        normalized_landmarks['hand_numeric'] = hand_numeric

        # Create feature vector - (40 features)
        feature_order = [
            'THUMB_CMC_x', 'THUMB_CMC_y', 'THUMB_MCP_x', 'THUMB_MCP_y',
            'THUMB_IP_x', 'THUMB_IP_y', 'THUMB_TIP_x', 'THUMB_TIP_y',
            'INDEX_FINGER_MCP_x', 'INDEX_FINGER_MCP_y', 'INDEX_FINGER_PIP_x', 'INDEX_FINGER_PIP_y',
            'INDEX_FINGER_DIP_x', 'INDEX_FINGER_DIP_y', 'INDEX_FINGER_TIP_x', 'INDEX_FINGER_TIP_y',
            'MIDDLE_FINGER_MCP_x', 'MIDDLE_FINGER_MCP_y', 'MIDDLE_FINGER_PIP_x', 'MIDDLE_FINGER_PIP_y',
            'MIDDLE_FINGER_DIP_x', 'MIDDLE_FINGER_DIP_y', 'MIDDLE_FINGER_TIP_x', 'MIDDLE_FINGER_TIP_y',
            'RING_FINGER_MCP_x', 'RING_FINGER_MCP_y', 'RING_FINGER_PIP_x', 'RING_FINGER_PIP_y',
            'RING_FINGER_DIP_x', 'RING_FINGER_DIP_y', 'RING_FINGER_TIP_x', 'RING_FINGER_TIP_y',
            'PINKY_MCP_x', 'PINKY_MCP_y', 'PINKY_PIP_x', 'PINKY_PIP_y',
            'PINKY_DIP_x', 'PINKY_DIP_y', 'PINKY_TIP_x', 'PINKY_TIP_y'
        ]

        # Build feature vector (40 features) from df_normalized
        feature_vector = []
        for feature in feature_order:
            if feature in normalized_landmarks:
                feature_vector.append(normalized_landmarks[feature])
            else:
                return jsonify({
                    'error': f'Missing feature after normalization: {feature}',
                    'status': 'error'
                }), 400

        # Build final input: hand numeric (0/1) + 40 features => 41 features
        if hand_numeric is None:
            return jsonify({'error': 'Unknown hand side (must be Left or Right)', 'status': 'error'}), 400

        X = np.array([[hand_numeric] + feature_vector])

        # Check if scaler expects different number of features
        scaler_features = scaler.n_features_in_ if hasattr(scaler, 'n_features_in_') else None

        logger.info(f"Feature vector size: {X.shape[1]}, Scaler expects: {scaler_features}")

        if scaler_features and scaler_features != X.shape[1]:
                return jsonify({
                    'error': f'Feature mismatch: X has {X.shape[1]} features, scaler expects {scaler_features}',
                    'status': 'error',
                    'debug_info': {
                        'x_shape': X.shape[1],
                        'scaler_expected': scaler_features
                    }
                }), 500

        # Scale features using the loaded scaler
        X_scaled = scaler.transform(X)

        # Make prediction
        prediction_encoded = model_data.predict(X_scaled)[0]

        # Decode prediction using label encoder
        if hasattr(label_encoder, 'inverse_transform'):
            prediction = label_encoder.inverse_transform([prediction_encoded])[0]
        else:
            # If label encoder is a dict
            prediction = prediction_encoded

        # Get prediction probability if available
        probabilities = None
        if hasattr(model_data, 'predict_proba'):
            proba = model_data.predict_proba(X_scaled)[0]

            # Get class labels
            if hasattr(model_data, 'classes_'):
                classes = model_data.classes_
            else:
                classes = label_encoder.classes_ if hasattr(label_encoder, 'classes_') else range(len(proba))

            probabilities = {
                (label_encoder.inverse_transform([c])[0] if hasattr(label_encoder, 'inverse_transform') else c): float(proba[i])
                for i, c in enumerate(classes)
            }

        logger.info(f"✓ Prediction: {prediction}")

        return jsonify({
            'status': 'success',
            'predicted_letter': str(prediction),
            'hand': normalized_landmarks.get('hand', 'Unknown'),
            'confidence': max(probabilities.values()) if probabilities else None,
            'timestamp': datetime.now().isoformat()
        }), 200

    except Exception as e:
        logger.error(f"✗ Prediction error: {str(e)}")
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 500

@app.route('/model-info', methods=['GET'])
def model_info():
    """Get information about loaded models"""
    if model_data is None or scaler is None or label_encoder is None:
        return jsonify({
            'error': 'Models not loaded',
            'status': 'error'
        }), 503

    # Get classes
    if hasattr(label_encoder, 'classes_'):
        classes = label_encoder.classes_.tolist()
    elif hasattr(model_data, 'classes_'):
        classes = model_data.classes_.tolist()
    else:
        classes = None

    scaler_features = scaler.n_features_in_ if hasattr(scaler, 'n_features_in_') else None

    return jsonify({
        'status': 'success',
        'model_type': type(model_data).__name__,
        'scaler_type': type(scaler).__name__,
        'scaler_features': scaler_features,
        'encoder_type': type(label_encoder).__name__,
        'classes': classes,
        'num_classes': len(classes) if classes else None,
        'num_features': model_data.n_features_in_ if hasattr(model_data, 'n_features_in_') else None
    }), 200

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'error': 'Endpoint not found',
        'available_endpoints': ['/health', '/predict', '/model-info'],
        'status': 'error'
    }), 404

if __name__ == '__main__':
    # Load models on startup
    models_loaded = load_models(
        model_path='models/best_SVM_model.pkl',
        scaler_path='models/svm_scaler.pkl',
        encoder_path='models/label_encoder.pkl'
    )

    if models_loaded:
        logger.info("Starting Flask API server...")
        app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
    else:
        logger.error("Failed to load models. Please ensure model, scaler, and label encoder exist.")