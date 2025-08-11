import os
import cv2
from cv2 import dnn_superres
from flask import Flask, request, jsonify, send_file
from flask.views import MethodView
from celery import Celery
from celery.result import AsyncResult
import time
app_name = 'upscale_app'
app = Flask(app_name)
app.config['UPLOAD_FOLDER'] = 'files'

celery = Celery(
    app_name,
    backend='redis://localhost:6379/1',
    broker='redis://localhost:6379/2'
)
celery.conf.update(app.config)
celery.conf.update(
    broker_connection_retry_on_startup=True
)

class ContextTask(celery.Task):
    def __call__(self, *args, **kwargs) -> 'ContextTask':
        with app.app_context():
            return self.run(*args, **kwargs)

celery.Task = ContextTask

@celery.task()
def upscale_image(input_image_path: str, output_image_path: str, model_path: str = 'models/EDSR_x2.pb') -> None:
    """
    :param input_image_path: путь к изображению для апскейла
    :param output_image_path: путь к выходному файлу
    :param model_path: путь к ИИ модели
    :return: 
    """
    scaler = dnn_superres.DnnSuperResImpl_create()
    scaler.readModel(model_path)
    scaler.setModel("edsr", 2)
    input_image = cv2.imread(input_image_path)
    upscaled_image = scaler.upsample(input_image)
    cv2.imwrite(output_image_path, upscaled_image)

class UpscalingView(MethodView):
    def get(self, task_id):
        
        task = AsyncResult(task_id, app=celery)
        return jsonify({
            'status': task.status,
        })
        
    def post(self) -> jsonify:
        try:
            input_image_path, output_image_path = self.save_uploaded_image()
            time.sleep(1)
            file_name = output_image_path[len(app.config['UPLOAD_FOLDER']) + 1:]
            print(input_image_path, output_image_path)
            task = upscale_image.delay(input_image_path, output_image_path)
            response = {
                'task_id': task.id,
                'file_name': file_name
            }
            return jsonify(response)
        except Exception as e:
            print(f"Error during image processing: {e}")
            return jsonify({'error': 'Internal Server Error'}), 500

    def save_uploaded_image(self) -> tuple[str, str]:
        uploaded_image = request.files.get('file')
        file_extension, file_name = uploaded_image.filename.split('.')[-1], uploaded_image.filename.split('.')[0]
        input_image_path = os.path.join('files', f'{file_name}.{file_extension}')
        output_image_path = os.path.join('files', f'{file_name}_upscaled.{file_extension}')
        uploaded_image.save(input_image_path)
        return input_image_path, output_image_path

class UpscaledImageView(MethodView):
    def get(self, file_name: str) -> send_file:
        return send_file(path_or_file=os.path.join(app.config['UPLOAD_FOLDER'], file_name))

upscaling_view = UpscalingView.as_view('upscaling_view')
upscaled_image_view = UpscaledImageView.as_view('upscaled_image_view')

app.add_url_rule('/tasks/<string:task_id>', view_func=upscaling_view, methods=['GET'])
app.add_url_rule('/upscale/', view_func=upscaling_view, methods=['POST'])
app.add_url_rule('/processed/<file_name>', view_func=upscaled_image_view, methods=['GET'])

if __name__ == '__main__':
    app.run(debug=True)

