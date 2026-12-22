# -*- coding: utf-8 -*-
"""موتور ساخت پانورامای ۳۶۰ با OpenCV — آقای املاک

قابلیت‌ها:
  • تشخیص همپوشانی بین عکس‌های متوالی (ORB + Homography)
  • چسباندن عکس‌ها به یک نوار بلند (stripe) برای هر اتاق
  • تبدیل نوار به استوانهٔ equirectangular و بستن دور
  • اگر OpenCV نبود → fallback به روش numpy (tour_engine.build)

اجرا روی سرور (Ubuntu): python3 -c "import cv2"
"""
import io
import math
import os

try:
    import cv2
    import numpy as np
    HAVE_CV = True
except Exception:
    cv2 = None
    import numpy as np
    HAVE_CV = False

OUT_W = 4096
OUT_H = 2048


# ---------------- ۱. تشخیص همپوشانی و چسباندن دو عکس ----------------
def _match_pair(img1, img2):
    """برمی‌گرداند: (ok, homography یا None, تعداد تطابق‌ها)"""
    if not HAVE_CV:
        return False, None, 0
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=3000)
    k1, d1 = orb.detectAndCompute(gray1, None)
    k2, d2 = orb.detectAndCompute(gray2, None)
    if d1 is None or d2 is None or len(k1) < 15 or len(k2) < 15:
        return False, None, 0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(d1, d2), key=lambda m: m.distance)
    # نسبت فاصلهٔ خوب: نصف بهترین‌ها
    good = [m for m in matches if m.distance < 60]
    if len(good) < 12:
        return False, None, len(good)

    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(dst, src, cv2.RANSAC, 4.0)
    inliers = int(mask.sum()) if mask is not None else 0
    if H is None or inliers < 10:
        return False, None, inliers
    return True, H, inliers


def _stitch_two(base, new):
    """عکس new را روی base می‌چسباند. خروجی: تصویر ترکیبی یا base."""
    if not HAVE_CV:
        return base
    ok, H, inl = _match_pair(base, new)
    if not ok:
        return base
    h = max(base.shape[0], new.shape[0])
    w = base.shape[1] + new.shape[1]
    warped = cv2.warpPerspective(new, H, (w, h))
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:base.shape[0], :base.shape[1]] = base
    # جای‌هایی که warped خالی است، از canvas پر شود
    empty = warped.sum(axis=2) == 0
    warped[empty] = canvas[empty]
    return warped


def stitch_strip(images):
    """چسباندن زنجیره‌ای عکس‌ها به یک نوار بلند.

    خروجی: (ok, نوار، تعداد جفت‌های موفق)
    """
    if not images:
        return False, None, 0
    if not HAVE_CV:
        return False, None, 0
    base = images[0]
    joined = 0
    for nxt in images[1:]:
        before = base.shape[1]
        base = _stitch_two(base, nxt)
        if base.shape[1] > before:
            joined += 1
        # سقف حافظه: اگر خیلی پهن شد، قطع کن
        if base.shape[1] > 12000:
            break
    return True, base, joined


# ---------------- ۲. تبدیل نوار به استوانه ----------------
def strip_to_equirect(strip, out_w=OUT_W, out_h=OUT_H, fov_h=360.0):
    """نوار بلند → پانورامای استوانه‌ای ۲:۱"""
    h, w = strip.shape[:2]
    if w < 10 or h < 10:
        return None
    ys, xs = np.mgrid[0:out_h, 0:out_w]
    # زاویهٔ افقی
    theta = (xs / out_w - 0.5) * 2 * math.pi
    # نگاشت استوانه‌ای: x متناسب با tan(theta)
    focal = (w / 2.0) / math.tan(math.radians(fov_h) / 2)
    sx = focal * np.tan(theta) + w / 2.0
    # نگاشت عمودی متناسب با زاویه
    phi = (ys / out_h - 0.5) * math.pi
    sy = np.tan(phi) * (h / math.pi) + h / 2.0
    sx = np.clip(sx, 0, w - 1).astype(np.int32)
    sy = np.clip(sy, 0, h - 1).astype(np.int32)
    out = strip[sy, sx]
    # پاک کردن لبه‌های خالی (بالا/پایین)
    out = cv2.GaussianBlur(out, (5, 5), 0) if HAVE_CV else out
    return out


def build_room(images, strip_fov=360.0):
    """ساخت استوانهٔ یک اتاق از چند عکس.

    خروجی: (ok, bytes JPEG, (w,h), joined_count)
    """
    try:
        mats = []
        for b in images:
            arr = np.frombuffer(b, dtype=np.uint8)
            im = (cv2.imdecode(arr, cv2.IMREAD_COLOR) if HAVE_CV
                  else None)
            if im is None:
                continue
            # سقف عرض برای حافظه
            if im.shape[1] > 1600:
                r = 1600 / im.shape[1]
                im = cv2.resize(im, (1600, int(im.shape[0] * r)))
            mats.append(im)
        if len(mats) < 2:
            return False, "دست‌کم ۲ عکس سالم لازم است.", (0, 0), 0

        ok, strip, joined = stitch_strip(mats)
        if not ok or strip is None:
            return False, "چسباندن عکس‌ها ممکن نشد (همپوشانی کافی نبود).", (0, 0), 0
        pano = strip_to_equirect(strip, fov_h=strip_fov)
        if pano is None:
            return False, "تبدیل به استوانه ممکن نشد.", (0, 0), joined
        ret, buf = cv2.imencode(".jpg", pano, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        if not ret:
            return False, "ذخیرهٔ JPEG ناموفق.", (0, 0), joined
        return True, buf.tobytes(), (pano.shape[1], pano.shape[0]), joined
    except Exception as ex:
        return False, "خطا: %s" % ex, (0, 0), 0


ROOMS = [
    ("hall", "هال / پذیرایی"),
    ("room1", "اتاق ۱"),
    ("room2", "اتاق ۲"),
    ("room3", "اتاق ۳"),
    ("kitchen", "آشپزخانه"),
    ("bath", "سرویس و حمام"),
    ("balcony", "بالکن / حیاط"),
]