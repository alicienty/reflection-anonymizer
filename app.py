import logging
import secrets
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException
from anonymizer import LocalModelError, detect, health

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024
TOKEN = secrets.token_urlsafe(32)
logging.getLogger('werkzeug').disabled = True

@app.before_request
def local_only():
    if request.host != '127.0.0.1:5055':
        return jsonify(error='Откройте http://127.0.0.1:5055'), 403
    if request.method == 'POST':
        if request.headers.get('Origin') != 'http://127.0.0.1:5055' or request.headers.get('X-Local-Token') != TOKEN:
            return jsonify(error='Обновите страницу приложения.'), 403

@app.after_request
def headers(response):
    response.headers['Cache-Control'] = 'no-store'
    response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'no-referrer'
    return response

@app.get('/')
def index():
    return render_template('index.html', token=TOKEN)

@app.get('/api/health')
def status():
    try:
        return jsonify(health())
    except LocalModelError as error:
        return jsonify(ready=False, error=str(error)), 503

@app.post('/api/detect')
def extract():
    data = request.get_json(silent=True)
    text = data.get('text') if isinstance(data, dict) else None
    if not isinstance(text, str) or not text.strip() or len(text) > 6000:
        return jsonify(error='Введите от 1 до 6000 символов.'), 400
    try:
        return jsonify(spans=detect(text))
    except LocalModelError as error:
        return jsonify(error=str(error)), 503

@app.errorhandler(Exception)
def failure(error):
    if isinstance(error, HTTPException):
        return jsonify(error='Запрос отклонён. Проверьте размер и формат текста.'), error.code
    # Never log exceptions containing source text or model responses.
    return jsonify(error='Не удалось обработать текст. Перезапустите приложение.'), 500

if __name__ == '__main__':
    from waitress import serve
    print('Откройте http://127.0.0.1:5055 • Для остановки нажмите Ctrl+C', flush=True)
    serve(app, host='127.0.0.1', port=5055, threads=2)
