"""Put drawn plates into photographs and return exact boxes."""
import cv2
import numpy as np

import plates


def weather(plate, r):
    """Bolts, dirt, fading, scratches and uneven light on a flat BGR plate."""
    img = plate.astype(np.float32)
    h, w = img.shape[:2]
    if r.random() < .75:                                    # bolts
        y = h * r.uniform(.12, .22) if h > w * .4 else h * .5
        for x in ([.2, .8] if h > w * .4 else [.03, .97]):
            c = (int(w * x), int(y))
            tone = r.uniform(70, 190)
            cv2.circle(img, c, int(h * .035), (tone,) * 3, -1, cv2.LINE_AA)
            cv2.circle(img, c, int(h * .035), (tone * .5,) * 3, 2, cv2.LINE_AA)
    rng = np.random.default_rng(r.randrange(2 ** 32))
    if r.random() < .6:                                     # dirt, heavier near the bottom
        blot = cv2.resize(rng.random((5, 9), np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        blot = np.clip(blot * np.linspace(.4, 1.2, h, dtype=np.float32)[:, None], 0, 1) * r.uniform(.05, .45)
        img = img * (1 - blot[..., None]) + np.float32([70, 95, 120]) * blot[..., None]
    if r.random() < .3:
        for _ in range(r.randint(1, 5)):
            p = (r.randrange(w), r.randrange(h))
            q = (int(p[0] + r.uniform(-60, 60)), int(p[1] + r.uniform(-30, 30)))
            cv2.line(img, p, q, (r.uniform(90, 200),) * 3, 1, cv2.LINE_AA)
    if r.random() < .35:                                    # sun fading
        a = r.uniform(.1, .4)
        img = img * (1 - a) + img.mean(2, keepdims=True) * a + 12 * a
    a, b = r.uniform(.75, 1.1), r.uniform(.75, 1.1)          # light falls off across the plate
    ramp = np.linspace(a, b, w, dtype=np.float32)[None, :, None]
    if r.random() < .5:
        ramp = np.linspace(a, b, h, dtype=np.float32)[:, None, None]
    return np.clip(img * ramp, 0, 255).astype(np.uint8)


def quad_for(box, aspect, r, tilt=4.0, cover=1.0):
    """Four corners for a plate of the given aspect centred on box, mildly rotated and skewed."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    w = max(bw, bh * aspect * .8) * cover
    h = w / aspect
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    q = np.float32([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    k = r.uniform(-.12, .12)                                # one side further away
    q[[0, 3], 1] *= 1 + k
    q[[1, 2], 1] *= 1 - k
    t = np.deg2rad(r.gauss(0, tilt))
    return q @ np.float32([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + np.float32([cx, cy])


def paste(img, plate, quad, r, gain=1.0, blur=0.0):
    """Warp plate to quad with soft edges. Returns the image and the true (x0,y0,x1,y1) box."""
    H, W = img.shape[:2]
    h, w = plate.shape[:2]
    target = max(np.ptp(quad[:, 0]), 1)
    if w > target * 2:                                      # avoid aliasing when shrinking a lot
        s = target * 2 / w
        plate = cv2.resize(plate, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = plate.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    rad = int(h * .1)
    cv2.rectangle(mask, (rad, 0), (w - 1 - rad, h - 1), 255, -1)
    cv2.rectangle(mask, (0, rad), (w - 1, h - 1 - rad), 255, -1)
    for c in [(rad, rad), (w - 1 - rad, rad), (rad, h - 1 - rad), (w - 1 - rad, h - 1 - rad)]:
        cv2.circle(mask, c, rad, 255, -1)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), quad.astype(np.float32))
    warped = cv2.warpPerspective(np.clip(plate * gain, 0, 255).astype(np.uint8), M, (W, H),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.warpPerspective(mask, M, (W, H), flags=cv2.INTER_LINEAR)
    ys, xs = np.where(alpha > 127)
    if len(xs) == 0:
        return img, None
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    if blur > 0:
        warped = cv2.GaussianBlur(warped, (0, 0), blur)
        alpha = cv2.GaussianBlur(alpha, (0, 0), max(.5, blur * .8))
    shadow = cv2.GaussianBlur(alpha, (0, 0), max(1, target * .012))
    shadow = np.roll(shadow, int(max(1, target * .01)), 0).astype(np.float32)[..., None] / 255 * .45
    a = alpha.astype(np.float32)[..., None] / 255
    out = img.astype(np.float32) * (1 - shadow)
    return np.clip(out * (1 - a) + warped * a, 0, 255).astype(np.uint8), box


def render(country, wide, r):
    """One drawn plate, weathered. Wide or square plates are drawn again until the shape fits, if the country has both."""
    for _ in range(12):
        pil, number, region, _c = plates.DRAW[country](r)
        if wide is None or (pil.width / pil.height > 2.7) == wide:
            break
    return weather(cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR), r), number


def swap(img, box, country, r):
    """Replace the plate at box (pixels) with a drawn plate, matching brightness and blur."""
    x0, y0, x1, y1 = [int(v) for v in box]
    H, W = img.shape[:2]
    bw, bh = x1 - x0, y1 - y0
    crop = img[max(0, y0):y1, max(0, x0):x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gain = float(np.clip(np.percentile(gray, 85) / 225, .4, 1.1))
    sharp = cv2.Laplacian(cv2.resize(gray, (160, 80)), cv2.CV_32F).var()
    blur = 0.4 if sharp > 900 else .8 if sharp > 250 else 1.3
    blur *= np.clip(bw / 140, .7, 2.2)
    px, py = int(bw * .06) + 2, int(bh * .1) + 2                 # erase the old plate first
    a, b, c, d = max(0, x0 - px), max(0, y0 - py), min(W, x1 + px), min(H, y1 + py)
    out = img.copy()
    if bw * bh < 60000:
        m = np.zeros((H, W), np.uint8)
        m[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2] = 255
        roi = slice(max(0, b - 12), min(H, d + 12)), slice(max(0, a - 12), min(W, c + 12))
        out[roi] = cv2.inpaint(out[roi], m[roi], 5, cv2.INPAINT_TELEA)
    else:
        out[y0:y1, x0:x1] = cv2.GaussianBlur(crop, (0, 0), bw * .12)
    plate, text = render(country, bw / max(1, bh) > 2.7 if r.random() < .85 else None, r)
    return *paste(out, plate, quad_for(box, plate.shape[1] / plate.shape[0], r, tilt=2.0), r, gain, blur), text


def scatter(img, country, r, avoid):
    """Place a plate at a random spot of a street photo, away from the boxes in avoid."""
    H, W = img.shape[:2]
    plate, text = render(country, None, r)
    asp = plate.shape[1] / plate.shape[0]
    for _ in range(40):
        w = W * np.exp(r.uniform(np.log(.035), np.log(.28)))
        h = w / asp
        if w < 22 or w > W * .9 or h > H * .8:
            continue
        x, y = r.uniform(w * .1, W - w * 1.1), r.uniform(H * .2, max(H * .2 + 1, H - h * 1.2))
        box = (x, y, x + w, y + h)
        if all(box[2] < a[0] or box[0] > a[2] or box[3] < a[1] or box[1] > a[3] for a in avoid):
            local = cv2.cvtColor(img[int(y):int(y + h) + 1, int(x):int(x + w) + 1], cv2.COLOR_BGR2GRAY).mean()
            gain = float(np.clip(.55 + local / 255 * .7, .45, 1.1))
            out, true = paste(img, plate, quad_for(box, asp, r, tilt=7), r, gain, r.uniform(.3, 1.4))
            return out, true, text
    return img, None, text


SIGNS = ["NOT IN SERVICE", "TAXI", "SAN BRUNO LTD", "Ferry Plaza", "ONE WAY", "STOP", "EXPRESS", "FOR HIRE", "Main + Mission", "BUS LANE", "SCHOOL BUS", "Airport", "CITY TOURS", "OUT OF SERVICE", "SALE",
         "行政执法", "出租", "青年大街", "银行", "公交", "新宿駅南口", "空車", "回送", "駐車場", "工事中", "빈차", "예약", "주차금지", "버스", "시청", "www.city.com", "Local Company", "HOPE", "DIESEL", "HYBRID", "TURBO"]


def sign(img, r, avoid):
    """Add writing that is not a plate: bus displays, shop and road signs, fleet numbers. It gets no label, so the finder learns to ignore it."""
    H, W = img.shape[:2]
    text = r.choice(SIGNS) if r.random() < .85 else str(r.randrange(100, 9999))
    face = "malgunbd.ttf" if any("\uac00" <= c <= "\ud7a3" for c in text) else "msyhbd.ttc" if any(ord(c) > 0x2fff for c in text) else r.choice(["arialbd.ttf", "bahnschrift.ttf", "georgiab.ttf", "consolab.ttf"])
    m = np.asarray(plates._mask(text, face, None, 0), np.float32) / 255
    m = cv2.copyMakeBorder(m, *[int(m.shape[0] * r.uniform(.15, .6))] * 2, *[int(m.shape[0] * r.uniform(.2, .9))] * 2, cv2.BORDER_CONSTANT)
    dark, light = [r.randint(5, 45) for _ in range(3)], [r.randint(200, 250) for _ in range(3)]
    style = r.random()
    if style < .4:                                          # lit letters made of dots
        ink, back = r.choice([(40, 190, 255), (30, 60, 250), (60, 230, 160), (240, 240, 240)]), dark
        k = max(2, m.shape[0] // 22)
        m = m * ((np.arange(m.shape[0]) % k > 0)[:, None] & (np.arange(m.shape[1]) % k > 0)[None])
    elif style < .75:
        ink, back = light, r.choice([(150, 70, 20), (60, 120, 20), (30, 30, 190), (40, 40, 40), (120, 40, 110)])
    else:
        ink, back = r.choice([dark, (160, 60, 20), (30, 30, 180)]), r.choice([light, (60, 200, 245)])
    panel = (np.float32(back) * (1 - m[..., None]) + np.float32(ink) * m[..., None]).astype(np.uint8)
    asp = panel.shape[1] / panel.shape[0]
    for _ in range(20):
        w = W * np.exp(r.uniform(np.log(.03), np.log(.35)))
        h = w / asp
        if w < 16 or h < 6 or h > H * .4:
            continue
        x, y = r.uniform(0, W - w), r.uniform(0, H - h)
        if all(x + w < a[0] or x > a[2] or y + h < a[1] or y > a[3] for a in avoid):
            return paste(img, panel, quad_for((x, y, x + w, y + h), asp, r, tilt=3), r, r.uniform(.5, 1.05), r.uniform(.3, 1.2))[0]
    return img


def camera(img, r):
    """Whole-image noise, colour shift and JPEG artefacts, so pasted plates share the camera."""
    f = img.astype(np.float32) * r.uniform(.8, 1.15)
    f *= np.float32([r.uniform(.94, 1.06) for _ in range(3)])
    f += np.random.default_rng(r.randrange(2 ** 32)).normal(0, r.uniform(1, 6), img.shape).astype(np.float32)
    img = np.clip(f, 0, 255).astype(np.uint8)
    if r.random() < .15:
        k = r.choice([3, 5])
        img = cv2.blur(img, (k, 1))
    return img
