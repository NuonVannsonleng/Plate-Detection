"""Draw license plates of Japan, South Korea, China and the United States with known text.

Sources for the formats, letters and region names are listed in docs/PLATES.md.
Every drawer returns (picture, number, region, country). The number has no spaces, dashes or dots.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = Path("C:/Windows/Fonts")

# Issuing offices of Japan, as printed on the plate.
JAPAN = dict(zip(
    "尾張小牧 一宮 春日井 名古屋 豊橋 三河 岡崎 豊田 秋田 青森 弘前 八戸 千葉 成田 習志野 市川 船橋 野田 柏 松戸 袖ヶ浦 市原 愛媛 福井 福岡 筑豊 北九州 久留米 福島 会津 郡山 白河 いわき 岐阜 飛騨 群馬 前橋 高崎 福山 広島 旭川 函館 北見 知床 釧路 室蘭 苫小牧 帯広 十勝 札幌 姫路 神戸 水戸 土浦 つくば 石川 金沢 岩手 平泉 盛岡 香川 高松 鹿児島 奄美 相模 湘南 川崎 横浜 高知 熊本 京都 三重 鈴鹿 四日市 伊勢志摩 宮城 仙台 宮崎 松本 諏訪 南信州 安曇野 長野 長崎 佐世保 奈良 飛鳥 長岡 上越 新潟 大分 岡山 倉敷 沖縄 和泉 堺 大阪 なにわ 佐賀 春日部 越谷 熊谷 大宮 川口 所沢 川越 滋賀 島根 出雲 浜松 沼津 富士山 伊豆 静岡 とちぎ 宇都宮 那須 日光 徳島 足立 江東 葛飾 江戸川 八王子 多摩 練馬 杉並 板橋 品川 世田谷 鳥取 富山 和歌山 庄内 山形 山口 下関 山梨".split(),
    "Owari-Komaki Ichinomiya Kasugai Nagoya Toyohashi Mikawa Okazaki Toyota Akita Aomori Hirosaki Hachinohe Chiba Narita Narashino Ichikawa Funabashi Noda Kashiwa Matsudo Sodegaura Ichihara Ehime Fukui Fukuoka Chikuho Kitakyushu Kurume Fukushima Aizu Koriyama Shirakawa Iwaki Gifu Hida Gunma Maebashi Takasaki Fukuyama Hiroshima Asahikawa Hakodate Kitami Shiretoko Kushiro Muroran Tomakomai Obihiro Tokachi Sapporo Himeji Kobe Mito Tsuchiura Tsukuba Ishikawa Kanazawa Iwate Hiraizumi Morioka Kagawa Takamatsu Kagoshima Amami Sagami Shonan Kawasaki Yokohama Kochi Kumamoto Kyoto Mie Suzuka Yokkaichi Ise-Shima Miyagi Sendai Miyazaki Matsumoto Suwa Minami-Shinshu Azumino Nagano Nagasaki Sasebo Nara Asuka Nagaoka Joetsu Niigata Oita Okayama Kurashiki Okinawa Izumi Sakai Osaka Naniwa Saga Kasukabe Koshigaya Kumagaya Omiya Kawaguchi Tokorozawa Kawagoe Shiga Shimane Izumo Hamamatsu Numazu Fujisan Izu Shizuoka Tochigi Utsunomiya Nasu Nikko Tokushima Adachi Koto Katsushika Edogawa Hachioji Tama Nerima Suginami Itabashi Shinagawa Setagaya Tottori Toyama Wakayama Shonai Yamagata Yamaguchi Shimonoseki Yamanashi".split()))
KANA = dict(zip("さすせそたちつてとなにぬねのはひふほまみむめもやゆよらりるろれわあいうえかきくけこを",
                "sa su se so ta chi tsu te to na ni nu ne no ha hi fu ho ma mi mu me mo ya yu yo ra ri ru ro re wa a i u e ka ki ku ke ko wo".split()))
KOREA = dict(zip("강원 경기 경남 경북 광주 대구 대전 부산 서울 세종 울산 인천 전남 전북 제주 충남 충북".split(),
                 "Gangwon Gyeonggi Gyeongnam Gyeongbuk Gwangju Daegu Daejeon Busan Seoul Sejong Ulsan Incheon Jeonnam Jeonbuk Jeju Chungnam Chungbuk".split()))
PRIVATE_KR, HIRE_KR = "가나다라마거너더러머버서어저고노도로모보소오조구누두루무부수우주허하호", "바사아자배"
HANGUL = dict(zip(PRIVATE_KR + HIRE_KR, "ga na da ra ma geo neo deo reo meo beo seo eo jeo go no do ro mo bo so o jo gu nu du ru mu bu su u ju heo ha ho ba sa a ja bae".split()))
CHINA = dict(zip("皖京闽甘粤桂贵琼冀黑豫鄂湘蒙苏赣吉辽宁青陕鲁沪晋川津藏新云浙渝",
                 ["Anhui", "Beijing", "Fujian", "Gansu", "Guangdong", "Guangxi", "Guizhou", "Hainan", "Hebei", "Heilongjiang", "Henan", "Hubei", "Hunan", "Inner Mongolia", "Jiangsu", "Jiangxi", "Jilin", "Liaoning", "Ningxia", "Qinghai", "Shaanxi", "Shandong", "Shanghai", "Shanxi", "Sichuan", "Tianjin", "Tibet", "Xinjiang", "Yunnan", "Zhejiang", "Chongqing"]))
CHINA_END = dict(zip("警学挂港澳领", ["(police)", "(learner)", "(trailer)", "(Hong Kong)", "(Macau)", "(consulate)"]))
# state: usual number patterns (A letter, D digit), number colour, plate colours top/bottom, state name colour
W, NAVY, RED, BLACK, GREEN = (246, 246, 244), (24, 36, 92), (186, 30, 40), (24, 24, 28), (20, 84, 56)
STATES = {
    "California": (["DAAADDD", "DAAADDD", "DDDDDAD"], NAVY, W, W, RED), "New York": (["AAADDDD"], NAVY, (236, 178, 52), (236, 178, 52), NAVY),
    "Texas": (["AAADDDD"], BLACK, W, W, BLACK), "Florida": (["AAADDD", "AAAADD", "DDDAAA"], GREEN, W, (238, 240, 226), GREEN),
    "Illinois": (["AADDDDD", "DDDDDDD"], RED, (205, 224, 242), W, NAVY), "Pennsylvania": (["AAADDDD"], NAVY, (60, 90, 160), (244, 214, 96), W),
    "Ohio": (["AAADDDD"], NAVY, (190, 215, 238), W, NAVY), "Georgia": (["AAADDDD"], BLACK, W, (246, 224, 200), BLACK),
    "North Carolina": (["AAADDDD"], NAVY, (222, 236, 246), W, RED), "Michigan": (["AAADDDD", "DAADDD"], NAVY, W, W, NAVY),
    "New Jersey": (["ADDAAA", "AAADDA"], BLACK, (244, 226, 130), W, BLACK), "Virginia": (["AAADDDD"], NAVY, W, W, NAVY),
    "Washington": (["AAADDDD"], NAVY, (214, 230, 242), W, RED), "Arizona": (["AAADDDD", "AAADAA"], GREEN, (150, 120, 190), (240, 214, 170), W),
    "Massachusetts": (["DAADDD", "DDDDAA", "DDDAAD"], RED, W, W, NAVY), "Tennessee": (["AAADDDD", "ADDDDA"], NAVY, (180, 210, 190), W, NAVY),
    "Indiana": (["DDDAAA", "DDDA"], NAVY, (200, 222, 240), W, NAVY), "Missouri": (["AADADA"], NAVY, W, (214, 228, 240), RED),
    "Maryland": (["DAADDDD"], BLACK, W, W, BLACK), "Wisconsin": (["AAADDDD", "DDDAAA"], BLACK, W, W, RED),
    "Colorado": (["AAADDD", "AAAADD"], W, GREEN, W, GREEN), "Minnesota": (["DDDAAA", "AAADDD"], NAVY, (190, 218, 238), W, NAVY),
    "South Carolina": (["AAADDD"], NAVY, (206, 224, 240), W, NAVY), "Alabama": (["DDADDDD", "DADDDDD"], NAVY, (190, 216, 238), W, NAVY),
    "Louisiana": (["DDDAAA", "AAADDD"], NAVY, W, (238, 220, 214), RED), "Kentucky": (["AAADDD", "DDDAAA"], NAVY, (210, 224, 240), W, NAVY),
    "Oregon": (["DDDAAA", "AAADDD"], NAVY, (208, 216, 232), W, NAVY), "Oklahoma": (["AAADDD"], NAVY, (150, 196, 220), W, NAVY),
    "Connecticut": (["AADDDDD", "DAAAAD"], NAVY, (120, 160, 206), W, NAVY), "Utah": (["DDDAA", "ADDDAA"], NAVY, W, (240, 206, 170), NAVY),
    "Iowa": (["AAADDD"], BLACK, (200, 220, 236), W, NAVY), "Nevada": (["DDDADD", "DDAADD"], NAVY, (214, 220, 236), (240, 226, 196), NAVY),
    "Arkansas": (["DDDAAA", "AAADDA"], NAVY, W, W, RED), "Mississippi": (["AAADDDD"], NAVY, (240, 232, 206), W, NAVY),
    "Kansas": (["DDDAAA", "DDDDAAA"], NAVY, (206, 222, 238), W, NAVY), "New Mexico": (["DDDAAA", "AAADDD"], RED, (244, 204, 60), (244, 204, 60), RED),
    "Nebraska": (["AAADDD"], NAVY, W, (236, 226, 200), NAVY), "Idaho": (["ADDDDDD"], NAVY, (226, 140, 130), W, NAVY),
    "West Virginia": (["DAADDD"], NAVY, W, W, NAVY), "Hawaii": (["AAADDD"], BLACK, W, W, BLACK), "New Hampshire": (["DDDDDDD"], GREEN, W, (200, 224, 204), GREEN),
    "Maine": (["DDDDAA"], NAVY, W, W, GREEN), "Rhode Island": (["AADDD", "DDDDDD"], NAVY, W, (200, 220, 236), NAVY), "Montana": (["DDDDDDA", "AAADDD"], W, (50, 80, 150), (50, 80, 150), W),
    "Delaware": (["DDDDDD"], (232, 196, 90), (30, 50, 100), (30, 50, 100), (232, 196, 90)), "South Dakota": (["DAADDD"], NAVY, (190, 216, 234), W, NAVY),
    "North Dakota": (["DDDAAA"], BLACK, (240, 200, 150), W, NAVY), "Alaska": (["AAADDD"], NAVY, (240, 190, 50), (240, 190, 50), NAVY),
    "District of Columbia": (["AADDDD"], NAVY, W, W, NAVY), "Vermont": (["AAADDD"], W, (24, 92, 62), (24, 92, 62), W), "Wyoming": (["DDDDDD", "DDDDD"], BLACK, (200, 220, 236), W, NAVY)}
SLOGANS = ["dmv.ca.gov", "EXCELSIOR", "EMPIRE STATE", "The Lone Star State", "Garden State", "SUNSHINE STATE", "Land of Lincoln", "visitPA.com", "First in Flight",
           "In God We Trust", "Evergreen State", "GRAND CANYON STATE", "Great Lakes", "Birthplace of Aviation", "Peach State", "The Spirit of America", "10,000 lakes", ""]
# thin fonts whose strokes we thicken with a round pen, which gives the rounded letters of stamped plates
THIN = [("bahnschrift.ttf", s) for s in ("Light", "SemiLight", "Light SemiCondensed", "Light Condensed", "SemiLight Condensed", "Regular", "Condensed")] + [
    (f, None) for f in ("segoeuil.ttf", "segoeuisl.ttf", "calibril.ttf", "calibri.ttf", "corbell.ttf", "GOTHIC.TTF", "ARIALN.TTF", "arial.ttf", "malgunsl.ttf", "Candaral.ttf", "ERASLGHT.TTF", "TCM_____.TTF", "TCCM____.TTF", "tahoma.ttf", "lucon.ttf", "consola.ttf", "DUBAI-LIGHT.TTF", "AGENCYR.TTF")]
THICK = [(f, None) for f in ("ARLRDBD.TTF", "FRAMDCN.TTF", "FRADMCN.TTF", "framd.ttf", "TCCB____.TTF", "GOTHICB.TTF", "seguisb.ttf", "segoeuib.ttf", "trebucbd.ttf", "DUBAI-MEDIUM.TTF", "corbelb.ttf", "AGENCYB.TTF", "ERASDEMI.TTF", "micross.ttf")]
THIN, THICK = [[(f, s) for f, s in faces if (FONTS / f).exists()] for faces in (THIN, THICK)]
NUMBER_FACES = [*["bahnschrift.ttf"] * 9, "arialbd.ttf", "ARIALNB.TTF", "tahomabd.ttf", "consolab.ttf", "calibrib.ttf", "verdanab.ttf"]
STYLES = ["Condensed", "Condensed", "SemiCondensed", "SemiCondensed", "Regular", "SemiLight Condensed", "SemiLight SemiCondensed", "SemiLight", "Bold SemiCondensed", "Bold Condensed", "SemiBold SemiCondensed", "SemiBold Condensed", "Bold", "SemiBold"]
JP_FACES, KR_FACES, CN_FACES = ["YuGothB.ttc", "YuGothB.ttc", "YuGothM.ttc", "YuGothR.ttc", "msgothic.ttc", "msyhbd.ttc"], ["malgunbd.ttf", "malgunbd.ttf", "malgunbd.ttf", "malgun.ttf"], ["msyhbd.ttc", "msyhbd.ttc", "msyh.ttc", "msyh.ttc", "msyhl.ttc", "simsun.ttc"]
NAME_FACES = ["arialbd.ttf", "ARIALNB.TTF", "georgiab.ttf", "timesbd.ttf", "tahomabd.ttf", "calibrib.ttf", "bahnschrift.ttf"]
SCRIPT_FACES = [f for f in ("BRUSHSCI.TTF", "segoescb.ttf", "segoeprb.ttf", "MISTRAL.TTF", "Inkfree.ttf") if (FONTS / f).exists()] or ["georgiaz.ttf"]


@lru_cache(maxsize=256)
def _font(name, size, style=None):
    name = name if (FONTS / name).exists() else "arialbd.ttf"
    f = ImageFont.truetype(str(FONTS / name), size)
    if style and name == "bahnschrift.ttf":
        f.set_variation_by_name(style)
    return f


def _flat_three(wide, middle, bend, pen):
    """The 3 of Korean and Chinese plates: a flat bar on top, a slanted stroke, then a bowl. No normal font has it."""
    k, m = 4, np.zeros((520, 480), np.uint8)                   # drawn four times too large, then made smaller
    x0, y0, w, h, p = 80, 80, wide * k, 90 * k - pen * k, pen * k
    y = y0 + h * middle / 100
    start = (x0 + w * bend / 100, y)
    turn = np.deg2rad(np.linspace(-90, 152, 60))
    ry = (y0 + h - y) / 2
    bowl = [(x0 + w * .47 + w * .53 * np.cos(t), y + ry + ry * np.sin(t)) for t in turn]
    path = np.int32([(x0, y0), (x0 + w, y0), start, *bowl])
    cv2.polylines(m, [path], False, 255, p, cv2.LINE_AA)
    img = Image.fromarray(m)
    img = img.crop(img.getbbox())
    return img.resize((max(1, img.width // k), max(1, img.height // k)), Image.LANCZOS)


def _with_flat_three(look, r, share):
    if r.random() < share:
        pen = min(20, max(6, _mask("I", *look).width + r.choice([-1, 0, 0, 1])))
        look.own = {**look.own, "3": ("flat 3", (r.randint(34, 48), r.randint(34, 46), r.randint(28, 52)), pen)}
    return look


@lru_cache(maxsize=8192)
def _mask(text, face, style, thick):
    """The strokes of a text, cut to their exact size, 90 pixels tall letters."""
    if face == "flat 3":
        return _flat_three(*style, thick)
    font = _font(face, 90, style)
    x0, y0, x1, y1 = font.getbbox(text)
    m = Image.new("L", (max(1, x1 - x0) + 28, max(1, y1 - y0) + 28), 0)
    ImageDraw.Draw(m).text((14 - x0, 14 - y0), text, 255, font=font)
    if thick:
        m = Image.fromarray(cv2.dilate(np.asarray(m), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thick, thick))))
    return m.crop(m.getbbox() or (0, 0, 2, 2))


def _put(img, text, box, color, face, style=None, thick=0, stretch=1.7):
    """Fit a text into a box, keeping it centred and not wider than stretch times its natural shape."""
    m, (x0, y0, x1, y1) = _mask(text, face, style, thick), box
    h = y1 - y0
    w = min(x1 - x0, m.width * h / m.height * stretch)
    m = m.resize((max(1, int(w)), max(1, int(h))), Image.LANCZOS)
    img.paste(Image.new("RGB", m.size, color), (int((x0 + x1 - w) / 2), int(y0)), m)


def _row(img, text, box, color, look, wide=(), other=None):
    """Characters in equal cells, like on a stamped plate. Those in wide get a wider cell and the other face."""
    x0, y0, x1, y1 = box
    gap, side, low = look.gap, (x1 - x0) * look.edge, (y1 - y0) * look.low
    x0, y0, x1, y1 = x0 + side, y0 + low, x1 - side, y1 - low
    share = [look.wide if c in wide else .45 if c in "-·" else .55 if c == " " else 1 for c in text]
    cell, x = (x1 - x0) / sum(share), x0
    for c, s in zip(text, share):
        w = cell * s
        if c == "-":
            img.paste(color, (int(x + w * .1), int(y0 + (y1 - y0) * .44), int(x + w * .9), int(y0 + (y1 - y0) * .56)))
        elif c == "·":
            r, cx, cy = max(2, w * .2), x + w / 2, (y0 + y1) / 2
            ImageDraw.Draw(img).ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
        elif c != " ":
            foreign = c in wide
            air, side = (y1 - y0) * (look.short if foreign else 0), w * (min(gap, .2) if foreign else gap) / 2
            inner = (x + side, y0 + air, x + w - side, y1 - air)
            _put(img, c, inner, color, *(other if foreign else look.own.get(c, look)), stretch=1.05 if c in "1I" else 1.7)
        x += w


class Look(tuple):
    """Font, style and extra thickness, and how much air is around each character. Some characters can have their own font."""


def _look(r):
    def face():
        kind = r.random()
        if kind < .55:
            return (*r.choice(THIN), r.choice([3, 5, 5, 7, 7, 9]))
        if kind < .75:
            return (*r.choice(THICK), r.choice([0, 0, 3]))
        return r.choice(NUMBER_FACES), r.choice(STYLES), r.choice([0, 0, 2, 4])
    look = Look(face())
    look.own = {c: face() for c in r.sample("0123456789ABCDEFGHJKLMNPQRSTUVWXYZ", r.randint(6, 24))} if r.random() < .5 else {}
    look.wide, look.short = r.uniform(.65, 1.35), r.uniform(0, .17)          # Korean letters are often as narrow as a digit
    look.gap, look.edge, look.low = r.uniform(.08, .42), r.uniform(0, .05), r.uniform(0, .1)
    return look


def _screws(img, r):
    """Two bolts that hold the plate, often right above the number."""
    if r.random() < .55:
        w, h, d = img.width, img.height, ImageDraw.Draw(img)
        x, y, s, g = w * r.uniform(.1, .3), h * r.choice([.1, .13, .88]), h * r.uniform(.022, .05), r.randint(60, 220)
        for cx in (x, w - x):
            d.ellipse([cx - s, y - s, cx + s, y + s], fill=(g, g, g), outline=(g // 2,) * 3)


def _plain(size, top, bottom=None):
    if bottom is None or bottom == top:
        return Image.new("RGB", size, top)
    t = np.linspace(0, 1, size[1], dtype=np.float32)[:, None, None]
    return Image.fromarray(np.broadcast_to(np.float32(top) * (1 - t) + np.float32(bottom) * t, (size[1], size[0], 3)).astype(np.uint8).copy())


def _digits(r, n):
    return "".join(r.choice("0123456789") for _ in range(n))


def japan(r):
    """Office and class on top, a kana and up to four digits below."""
    white, green, yellow, black = (240, 242, 240), (14, 84, 58), (244, 196, 34), (22, 24, 26)
    style = r.choices(["private", "kei", "hire", "kei hire", "picture"], [48, 24, 14, 4, 10])[0]
    bg, ink = {"private": (white, green), "kei": (yellow, black), "hire": (green, white), "kei hire": (black, yellow), "picture": (white, green)}[style]
    ink = tuple(int(min(255, max(0, v + r.randint(-14, 14)))) for v in ink)
    img = _plain((330, 165), bg)
    d = ImageDraw.Draw(img)
    if style == "picture":                                      # local plates with a pale picture behind the text
        tint = r.choice([(170, 205, 235), (240, 190, 205), (190, 225, 180), (245, 215, 150)])
        for _ in range(r.randint(2, 6)):
            x, y, s = r.randrange(330), r.randrange(165), r.randint(20, 90)
            d.ellipse([x - s, y - s // 2, x + s, y + s // 2], fill=tuple(int((a + b) / 2) for a, b in zip(tint, bg)))
        if r.random() < .4:
            d.rectangle([2, 2, 327, 162], outline=(240, 200, 40), width=7)
    kanji = r.choice(list(JAPAN))
    cls = r.choices(["5", "3", "1", "4", "2", "8", "7"], [36, 32, 6, 14, 4, 6, 2])[0]
    cls += _digits(r, 2) if r.random() < .85 else r.choice(["", _digits(r, 1)])
    kana = r.choice("あいうえかきくけこを") if style == "hire" else r.choice("りれ") if style == "kei hire" else r.choice("さすせそたちつてとなにぬねのはひふほまみむめもやゆよらりるろれわ" + ("あいうえかきくけこを" if style == "kei" else ""))
    serial = str(r.randrange(1, 10000)) if r.random() < .25 else f"{r.randrange(1000, 10000)}"
    look, local = _with_flat_three(_look(r), r, 0.12), (r.choice(JP_FACES), None, r.choice([0, 0, 3, 3, 5]))
    n, dx, dy = len(kanji), r.randint(-6, 6), r.randint(-3, 3)
    wide = 36 * n if n < 3 else 112
    left = 165 - (wide + 14 + 26 * len(cls)) / 2 + dx
    for i, c in enumerate(kanji):
        cell = wide / n
        _put(img, c, (left + i * cell + 1, 14 + dy, left + (i + 1) * cell - 1, 51 + dy), ink, *local, stretch=1.15)
    _row(img, cls, (left + wide + 14, 13 + dy, left + wide + 14 + 26 * len(cls), 51 + dy), ink, look)
    _put(img, kana, (12 + dx / 2, 88 + dy, 50 + dx / 2, 124 + dy), ink, *local, stretch=1.2)
    shown = f"{serial[:2]}-{serial[2:]}" if len(serial) == 4 else serial.rjust(4, "·")
    _row(img, shown, (62 + dx / 2, 64 + dy, 318, 150 + dy), ink, look)
    _screws(img, r)
    return img, f"{cls}{kana}{serial}", JAPAN[kanji], "Japan"


def korea(r):
    """Private plates on one line, taxis, buses and trucks with a region name, and the older green plates."""
    white, green, yellow, black = (240, 242, 240), (22, 92, 66), (244, 190, 30), (24, 24, 28)
    style = r.choices(["long", "short", "hire long", "hire short", "green region", "green", "electric"], [44, 16, 8, 10, 8, 6, 8])[0]
    hire = "hire" in style
    letter, serial = r.choice(HIRE_KR if hire else PRIVATE_KR), _digits(r, 4)
    front = _digits(r, 2) if hire or "green" in style or r.random() < .45 else str(r.randrange(100, 800))
    region = r.choice(list(KOREA)) if hire or style == "green region" else ""
    look, local = _with_flat_three(_look(r), r, 0.85), (r.choice(KR_FACES), None, r.choice([0, 3, 5, 7, 9]))
    ink, bg = (white if "green" in style else (30, 40, 90) if hire and r.random() < .4 else black), (yellow if hire else green if "green" in style else (150, 200, 228) if style == "electric" else (182, 214, 60) if r.random() < .04 else white)
    if style in ("long", "electric", "hire long"):
        img, left = _plain((520, 110), bg), 16
        if style == "long" and len(front) == 3 and r.random() < .6:
            img.paste((40, 84, 170), (4, 4, 44, 106)); left = 52
            _put(img, "KOR", (8, 80, 40, 94), white, "arialbd.ttf")
        if hire:
            for i, c in enumerate(region):
                _put(img, c, (16, 14 + i * 43, 58, 52 + i * 43), ink, *local, stretch=1.2)
            left = 66
        _row(img, f"{front}{letter} {serial}", (left, 14, 506, 96), ink, look, HANGUL, local)
    elif style == "short":
        img = _plain((335, 155), bg)
        _row(img, f"{front}{letter} {serial}", (14, 36, 322, 120), ink, look, HANGUL, local)
    else:
        img = _plain((335, 170), bg)
        if region:
            for i, c in enumerate(region):
                _put(img, c, (88 + i * 42, 14, 126 + i * 42, 52), ink, *local, stretch=1.2)
            _row(img, front, (184, 13, 246, 53), ink, look)
            _put(img, letter, (14, 86, 62, 134), ink, *local, stretch=1.2)
            _row(img, serial, (72, 64, 322, 156), ink, look)
        else:
            _row(img, front + letter, (96, 13, 240, 55), ink, look, HANGUL, local)
            _row(img, serial, (24, 64, 312, 156), ink, look)
    d = ImageDraw.Draw(img)
    if r.random() < .75:
        d.rounded_rectangle([3, 3, img.width - 4, img.height - 4], 10, outline=ink, width=3)
    _screws(img, r)
    return img, front + letter + serial, KOREA.get(region, ""), "South Korea"


def china(r):
    """Province character, city letter, then five places, or six for electric cars."""
    style = r.choices(["blue", "green", "yellow", "yellow two lines", "police", "black"], [58, 18, 7, 9, 5, 3])[0]
    prov = r.choice(list(CHINA)) if r.random() < .8 else r.choice("京沪粤辽陕川浙苏")
    city, letters = r.choice("AAAABBCDEFGHJKLMNPQRSTUVWXYZ"), "ABCDEFGHJKLMNPQRSTUVWXYZ"
    if style == "green":
        tail = r.choice("DDDDFFABCEGHJK") + r.choice([_digits(r, 5), r.choice(letters) + _digits(r, 4)])
    else:
        tail = r.choice(["DDDDD", "ADDDD", "DADDD", "DDADD", "DDDAD", "DDDDA", "AADDD", "ADDDA", "DAADD", "DDDAA", "DDAAD"])
        tail = "".join(r.choice(letters) if c == "A" else r.choice("0123456789") for c in tail)
        if style == "police" or r.random() < .03:
            tail = tail[:4] + ("警" if style == "police" else r.choice("学挂港澳领"))
    white, black = (240, 242, 244), (24, 24, 28)
    blue = (r.randint(10, 50), r.randint(60, 100), r.randint(170, 215))
    bg, ink = {"blue": (blue, white), "yellow": ((240, 180, 30), black), "yellow two lines": ((240, 180, 30), black), "police": (white, black), "black": ((26, 26, 30), white), "green": (white, black)}[style]
    look, local = _with_flat_three(_look(r), r, 0.85), (r.choice(CN_FACES), None, r.choice([0, 0, 3, 3, 5]))
    special = set(CHINA) | set(CHINA_END)
    if style == "yellow two lines":
        img = _plain((440, 220), bg)
        _put(img, prov, (96, 16, 180, 78), ink, *local, stretch=1.3)
        _put(img, city, (250, 16, 320, 78), ink, *look, stretch=1.5)
        _row(img, tail, (24, 92, 416, 206), ink, look, special, local)
    else:
        img = _plain((480 if style == "green" else 440, 140), (232, 244, 234) if style == "green" else bg, (90, 196, 120) if style == "green" else None)
        dot = "·" if style != "police" and r.random() < .9 else ""
        x0, x1 = 16, img.width - 16
        cell = (x1 - x0) / (2 + len(tail) + .3)
        _put(img, prov, (x0 + 2, 26, x0 + cell - 3, 114), ink, *local, stretch=1.1)
        _row(img, city, (x0 + cell, 25, x0 + 2 * cell, 115), ink, look)
        if dot:
            _row(img, dot, (x0 + 2 * cell, 25, x0 + 2.3 * cell, 115), ink, look)
        for i, c in enumerate(tail):
            a = x0 + (2.3 + i) * cell
            if c in special:
                _put(img, c, (a + 2, 26, a + cell - 3, 114), (200, 30, 40) if c == "警" else ink, *local, stretch=1.1)
            else:
                _row(img, c, (a, 25, a + cell, 115), ink, look)
    if r.random() < .8:
        ImageDraw.Draw(img).rounded_rectangle([4, 4, img.width - 5, img.height - 5], 9, outline=ink, width=3)
    _screws(img, r)
    return img, prov + city + tail, CHINA[prov], "China"


def usa(r):
    """State name on top, the number in the middle, often a slogan below. The usual look of each state, simplified."""
    state = r.choice(["California", "New York", "Texas", "Florida"]) if r.random() < .3 else r.choice(list(STATES))
    patterns, ink, top, bottom, name_ink = STATES[state]
    if r.random() < .12:                                        # special editions
        ink, top, bottom, name_ink = r.choice([((240, 190, 50), (24, 26, 40), (24, 26, 40), (240, 190, 50)), (BLACK, W, (200, 222, 240), BLACK), (NAVY, W, W, NAVY)])
    A = "ABCDEFGHJKLMNPRSTUVWXYZ" if r.random() < .7 else "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    text = "".join(r.choice(A) if c == "A" else r.choice("0123456789") for c in r.choice(patterns))
    if r.random() < .16:                                        # personal plates
        text = "".join(r.choice(r.choice([A, A, A + "0123456789"])) for _ in range(r.choice([3, 4, 5, 6, 7, 7, 7, 8])))
    img, look = _plain((360, 180), top, bottom), _with_flat_three(_look(r), r, 0.05)
    d = ImageDraw.Draw(img)
    if r.random() < .3:                                         # a pale picture behind the number
        for _ in range(r.randint(1, 4)):
            x, y, s = r.randrange(360), r.randrange(40, 160), r.randint(15, 60)
            d.ellipse([x - s, y - s // 2, x + s, y + s // 2], fill=tuple(int((a * 3 + r.randint(80, 220)) / 4) for a in bottom))
    face = r.choice(SCRIPT_FACES) if state == "California" and r.random() < .75 else r.choice(NAME_FACES)
    shown = state if face in SCRIPT_FACES or r.random() < .4 else state.upper()
    _put(img, shown, (62, 9, 298, 36), name_ink, face, stretch=1.5)
    cut = next((i for i in range(1, len(text)) if text[i].isdigit() != text[i - 1].isdigit()), 3) if len(text) > 4 else 0
    split = r.choice(["", " ", " ", "·", "-"]) if cut else ""
    _row(img, text[:cut] + split + text[cut:], (16, 48, 344, r.randint(132, 142)), ink, look)
    if r.random() < .75 and (slogan := r.choice(SLOGANS)):
        _put(img, slogan, (90, 152, 270, 168), name_ink, r.choice(NAME_FACES), stretch=1.2)
    for x in (10, 326):
        if r.random() < .35:                                    # registration stickers
            y = r.choice([8, 148])
            d.rectangle([x, y, x + 24, y + 22], fill=r.choice([(220, 60, 50), (60, 130, 200), (240, 200, 40), (60, 160, 90), (230, 120, 40)]))
    if r.random() < .3:                                         # dealer frame that hides the edge
        ink = r.choice([(25, 25, 28), (190, 190, 195)])
        d.rectangle([0, 0, 359, 179], outline=ink, width=r.randint(8, 16))
    _screws(img, r)
    return img, text, state, "United States"


DRAW = {"Japan": japan, "South Korea": korea, "China": china, "United States": usa}
