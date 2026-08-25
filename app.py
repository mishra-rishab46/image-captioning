import base64
import os
from flask import Flask, render_template, request, jsonify
import model_engine

app = Flask(__name__, template_folder='templates', static_folder='static')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy",
        "service": "Image Captioning AI",
        "version": "1.0.0",
        "has_pil": model_engine.HAS_PIL
    })

@app.route('/api/models', methods=['GET'])
def list_models():
    return jsonify(model_engine.MODELS_INFO)

@app.route('/api/caption', methods=['POST'])
def generate_caption_route():
    try:
        model_id = request.form.get('model_id', 'blip-transformer')
        image_bytes = None

        # Check multipart file upload
        if 'image' in request.files:
            file = request.files['image']
            if file.filename != '':
                image_bytes = file.read()

        # Check JSON base64 upload
        if image_bytes is None and request.is_json:
            data = request.get_json()
            model_id = data.get('model_id', model_id)
            image_data = data.get('image_data', '')
            if image_data:
                # Strip header if present (e.g. data:image/jpeg;base64,...)
                if ',' in image_data:
                    image_data = image_data.split(',', 1)[1]
                image_bytes = base64.b64decode(image_data)

        if not image_bytes:
            return jsonify({
                "error": "No image provided. Please upload an image file or supply base64 image data."
            }), 400

        result = model_engine.generate_caption(image_bytes, model_id=model_id)
        return jsonify(result)

    except Exception as e:
        print(f"Error processing caption request: {e}")
        return jsonify({
            "error": f"Failed to generate image caption: {str(e)}"
        }), 500

if __name__ == '__main__':
    print("Starting Image Captioning AI server on http://127.0.0.1:5000...")
    app.run(host='127.0.0.1', port=5000, debug=True)
