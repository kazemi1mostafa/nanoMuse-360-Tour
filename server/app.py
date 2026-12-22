# -*- coding: utf-8 -*-
"""
نمونه سرور Flask برای اجرای موتور تور مجازی
برای استفاده در پروژه اصلی، این روت‌ها را به app.py خود اضافه کنید.
"""
from flask import Flask, request, jsonify, send_from_directory
import os

app = Flask(__name__)

# ایمپورت توابع پردازش تصویر
from tour_cv import stitch_strip, strip_to_equirect
import cv2, numpy as np, io

@app.route('/')
def index():
    return send_from_directory('../client', 'index.html')

@app.route('/api/build_tour', methods=['POST'])
def api_build_tour():
    try:
        room_name = request.form.get('room_name')
        photos = []
        i = 0
        while True:
            key = f'photo_{i}'
            if key not in request.form: break
            data_url = request.form[key]
            if ',' in data_url:
                header, encoded = data_url.split(',', 1)
            else:
                encoded = data_url
            img_bytes = io.BytesIO(np.frombuffer(encoded.encode(), dtype=np.uint8))
            img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
            if img is not None: photos.append(img)
            i += 1
        
        if len(photos) < 2:
            return jsonify({"error": "تعداد عکس کافی نیست"}), 400
            
        ok, strip, joined = stitch_strip(photos)
        if not ok or strip is None:
            return jsonify({"error": "چسباندن ناموفق بود"}), 400
            
        pano = strip_to_equirect(strip)
        if pano is None:
            return jsonify({"error": "تبدیل استوانه خطا داد"}), 500
            
        # بررسی کیفیت ساده
        gray = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY)
        issues = []
        score = 100
        if np.mean(gray) < 40: issues.append("تاریک"); score -= 30
        if np.sum(gray > 250) / gray.size > 0.05: issues.append("سوخته"); score -= 20
        
        ret, buf = cv2.imencode('.jpg', pano, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return jsonify({
            "status": "ok", 
            "pano_bytes": list(buf), 
            "quality": {"score": max(0, score), "issues": issues}
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)
