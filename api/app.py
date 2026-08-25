from flask import Flask, request, jsonify
from flask_cors import CORS
from marshmallow import ValidationError
import logging
import time
import yaml

from src.predict import DropoutPredictor
from api.schemas import StudentInputSchema, BatchInputSchema
from api.errors import APIError, register_error_handlers

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)
register_error_handlers(app)

with open("config.yaml") as f:
    config = yaml.safe_load(f)

predictor = DropoutPredictor()
input_schema = StudentInputSchema()
batch_schema = BatchInputSchema()


@app.before_request
def log_request():
    request.start_time = time.time()


@app.after_request
def log_response(response):
    duration = time.time() - request.start_time
    logger.info(f"{request.method} {request.path} — {response.status_code} — {duration:.3f}s")
    return response


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({"status": "healthy", "model_loaded": predictor.model is not None}), 200


@app.route("/predict", methods=["POST"])
def predict():
    json_data = request.get_json(silent=True)
    if not json_data:
        raise APIError("No input data provided", 400)

    try:
        validated_data = input_schema.load(json_data)
    except ValidationError as err:
        raise APIError("Validation failed", 422, payload=err.messages)

    try:
        result = predictor.predict(validated_data)
        return jsonify({
            "success": True,
            "prediction": result
        }), 200
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise APIError("Prediction failed", 500)


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    json_data = request.get_json(silent=True)
    if not json_data:
        raise APIError("No input data provided", 400)

    try:
        validated_data = batch_schema.load(json_data)
    except ValidationError as err:
        raise APIError("Validation failed", 422, payload=err.messages)

    try:
        results = predictor.predict_batch(validated_data["students"])
        return jsonify({
            "success": True,
            "count": len(results),
            "predictions": results
        }), 200
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise APIError("Batch prediction failed", 500)


@app.route("/model/info", methods=["GET"])
def model_info():
    return jsonify({
        "model_type": type(predictor.model).__name__,
        "features_numeric": config["features"]["numeric"],
        "features_categorical": config["features"]["categorical"]
    }), 200


if __name__ == "__main__":
    app.run(
        host=config["api"]["host"],
        port=config["api"]["port"],
        debug=config["api"]["debug"]
    )
