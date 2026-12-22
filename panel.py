"""Forecast panel for the sky wallpaper: data feeds, icons and the drawn overlay.

Open-Meteo (forecast, air quality), Environment Canada (alerts, Canada only), NOAA SWPC (Kp, solar wind).
Everything is fetched and drawn in background threads; the renderer only uploads the finished picture.
"""
import json
import math
import threading
import time
import urllib.request
from datetime import datetime

from PIL import Image, ImageDraw, ImageFilter, ImageFont

INK, DIM, PINK = (246, 226, 236), (196, 150, 170), (255, 96, 138)
BLUE, AMBER, RED = (120, 180, 255), (255, 196, 84), (255, 84, 84)
KIND = {0: "sun", 1: "sun", 2: "part", 3: "cloud", 45: "fog", 48: "fog", 56: "ice", 57: "ice", 66: "ice", 67: "ice",
        71: "snow", 73: "snow", 75: "snow", 77: "snow", 85: "snow", 86: "snow", 95: "storm", 96: "storm", 99: "storm"}


def icon_kind(code):
    return KIND.get(int(code), "rain")


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "desktop-wallpaper/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


def inside(x, y, ring):
    hit = False
    for (x0, y0, *_), (x1, y1, *_) in zip(ring, ring[1:]):
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            hit = not hit
    return hit


def utc(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


class Forecast:
    """Refreshes each feed on its own; a feed that fails keeps its last value for a while."""

    def __init__(self, location):
        self.location = location
        self.hourly, self.daily, self.now, self.alerts = [], [], {}, []
        self.aqi = self.kp_max = self.wind = None
        self.version, self.stamp = 0, {}
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        due = {}
        jobs = (("forecast", self._forecast, 900), ("alerts", self._alerts, 600), ("air", self._air, 3600),
                ("space", self._space, 1800))
        while True:
            loc = self.location()
            for name, fn, every in jobs:
                if loc and time.time() >= due.get(name, 0):
                    try:
                        fn(*(round(v, 2) for v in loc))
                        due[name], self.stamp[name] = time.time() + every, time.time()
                        self.version += 1
                    except Exception as e:
                        print(f"{name} fetch failed: {e}", flush=True)
                        due[name] = time.time() + 120
                        if time.time() - self.stamp.get(name, 0) > 3 * 3600:      # too old to show
                            self._forget(name)
            time.sleep(5)

    def _forget(self, name):
        if name == "forecast":
            self.hourly, self.daily, self.now = [], [], {}
        elif name == "alerts":
            self.alerts = []
        elif name == "air":
            self.aqi = None
        else:
            self.kp_max = self.wind = None
        self.version += 1

    def _forecast(self, lat, lon):
        d = get(f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&timezone=auto&timeformat=unixtime"
                "&current=apparent_temperature,relative_humidity_2m,wind_speed_10m,wind_gusts_10m,snow_depth"
                "&hourly=uv_index,temperature_2m,precipitation_probability,precipitation,weather_code,is_day,cloud_cover_low,"
                "cloud_cover_mid,cloud_cover_high,wind_speed_10m,wind_direction_10m,snow_depth"
                "&daily=weather_code,temperature_2m_max,temperature_2m_min,sunrise,sunset,uv_index_max,"
                "precipitation_probability_max,precipitation_sum,snowfall_sum&forecast_days=6&forecast_hours=27")
        rows = lambda t: [dict(zip(t, v)) for v in zip(*t.values())]
        self.hourly = [h for h in rows(d["hourly"]) if h["temperature_2m"] is not None]
        self.daily, self.now = rows(d["daily"]), d["current"]

    def _alerts(self, lat, lon):
        d = get("https://api.weather.gc.ca/collections/weather-alerts/items?f=json&limit=30"
                f"&bbox={lon - .01:.2f},{lat - .01:.2f},{lon + .01:.2f},{lat + .01:.2f}")
        out = {}
        for f in d.get("features", []):
            p, g = f["properties"], f["geometry"]
            polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
            if not any(inside(lon, lat, poly[0]) for poly in polys) or p.get("status_en") in ("ended", "cancelled"):
                continue
            start = utc(p.get("validity_datetime") or p["publication_datetime"])
            end = utc(p.get("event_end_datetime") or p["expiration_datetime"])
            if end > time.time():
                rank = {"warning": 0, "watch": 1, "advisory": 2}.get(p.get("alert_type"), 3)
                out[p["alert_name_en"]] = (rank, start, end, p["alert_name_en"].upper(), p.get("risk_colour_en"))
        self.alerts = sorted(out.values())

    def _air(self, lat, lon):
        d = get(f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lat}&longitude={lon}&current=us_aqi")
        self.aqi = d["current"].get("us_aqi")

    def _space(self, *_):
        rows = get("https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json")
        t = time.time()
        soon = [float(r["kp"]) for r in rows if -10800 < utc(r["time_tag"] + "Z") - t < 86400]
        self.kp_max = max(soon) if soon else None
        self.wind = get("https://services.swpc.noaa.gov/products/summary/solar-wind-speed.json")[0].get("proton_speed")

    def at(self, ts):
        """Forecast at a moment, blended between hours (weather code from the nearest one)."""
        h = self.hourly
        if len(h) < 2:
            return None
        f = max(0.0, min(len(h) - 1.001, (ts - h[0]["time"]) / 3600))
        a, b, k = h[int(f)], h[int(f) + 1], f % 1
        out = {n: (a[n] or 0) * (1 - k) + (b[n] or 0) * k for n in a}
        near = b if k > 0.5 else a
        out["weather_code"], out["wind_direction_10m"] = near["weather_code"], near["wind_direction_10m"]
        return out


def draw_icon(kind, px, night=False):
    n = 128                                       # drawn large, then shrunk: smooth edges
    im = Image.new("RGBA", (n, n))
    d = ImageDraw.Draw(im)
    sun, cloud = (255, 200, 92, 255), (226, 206, 220, 255)

    def ball(cx, cy, r, rays=True):
        if night:
            m = Image.new("L", (n, n))
            q = ImageDraw.Draw(m)
            q.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
            q.ellipse((cx - r * .35, cy - r * 1.15, cx + r * 1.55, cy + r * .75), fill=0)
            im.paste((226, 220, 255, 255), (0, 0), m)
            return
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=sun)
        for i in range(8 if rays else 0):
            a = i * math.pi / 4
            d.line([(cx + math.cos(a) * r * k, cy + math.sin(a) * r * k) for k in (1.35, 1.75)], fill=sun, width=8)

    def puff(dy=0):
        for x, y, r in ((40, 74, 22), (64, 58, 28), (90, 72, 22)):
            d.ellipse((x - r, y - r + dy, x + r, y + r + dy), fill=cloud)
        d.rounded_rectangle((20, 70 + dy, 110, 96 + dy), 13, fill=cloud)

    if kind == "sun":
        ball(64, 64, 30)
    elif kind == "part":
        ball(82, 40, 21)
        puff(14)
    elif kind == "fog":
        puff(-22)
        for y in (88, 104, 120):
            d.line((22, y, 106, y), fill=cloud, width=8)
    else:
        puff(-14 if kind != "cloud" else 0)
        blue = (*BLUE, 255)
        if kind == "rain":
            for x in (40, 64, 88):
                d.line((x, 92, x - 9, 118), fill=blue, width=8)
        elif kind == "ice":
            for x in (42, 84):
                d.line((x, 92, x - 7, 114), fill=blue, width=8)
            d.polygon(((64, 90), (74, 105), (64, 122), (54, 105)), fill=(210, 240, 255, 255))
        elif kind == "snow":
            for x, y in ((40, 98), (64, 110), (88, 98)):
                d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(255, 255, 255, 255))
        elif kind == "storm":
            d.polygon(((70, 80), (48, 106), (62, 106), (54, 126), (82, 98), (67, 98), (78, 80)), fill=(255, 214, 90, 255))
    return im.resize((px, px), Image.LANCZOS)


class Panel:
    """Draws the forecast to a picture whenever the data or the minute changes."""

    def __init__(self, W, H, fc, font_path):
        self.W, self.H, self.fc, self.path = W, H, fc, font_path
        self.s, self.wide = min(W, H) / 1080, W >= H
        self.fonts, self.icons = {}, {}
        self.graph = None                      # (x0, x1, y0, y1, t0, t1) for the time-lapse marker
        self.extra = lambda: {}                # live values supplied by the sky (moon, Kp)
        self.ready, self.key = None, None
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            key = (self.fc.version, int(time.time() // 300))
            if key != self.key and self.fc.hourly:
                self.key = key
                try:
                    self.ready = self.draw()
                except Exception as e:
                    print("panel draw failed:", repr(e), flush=True)
            time.sleep(1)

    def font(self, size):
        px = max(9, int(size * self.s))
        if px not in self.fonts:
            self.fonts[px] = ImageFont.truetype(self.path, px)
        return self.fonts[px]

    def icon(self, kind, size, night):
        k = (kind, int(size * self.s), night)
        if k not in self.icons:
            self.icons[k] = draw_icon(kind, k[1], night)
        return self.icons[k]

    def draw(self):
        W, H, s, fc = self.W, self.H, self.s, self.fc
        im = Image.new("RGBA", (W, H))
        d = ImageDraw.Draw(im)
        T = lambda x, y, t, size, col=INK, a="la": d.text((x, y), t, font=self.font(size), fill=(*col, 255), anchor=a)
        hz, m = H * .72, 44 * s
        hours = [h for h in fc.hourly if h["time"] > time.time() - 3600][:25]

        # alerts, top centre
        y = 34 * s
        for rank, start, end, name, risk in fc.alerts[:2]:
            col = RED if risk in ("red", "orange") else AMBER if rank < 3 else DIM
            f = lambda t: time.strftime("%a %H:%M", time.localtime(t))
            when = f"until {f(end)}" if start <= time.time() else f"{f(start)} - {f(end)}"
            size = 25 if rank < 3 else 19
            if not self.wide:
                y = max(y, 250 * s)
            w = max(d.textlength(name, font=self.font(size)), d.textlength(when, font=self.font(19))) + 96 * s
            h = (size + 42) * s
            x = W / 2 - w / 2
            d.rounded_rectangle((x, y, x + w, y + h), 10 * s, fill=(24, 8, 20, 205), outline=(*col, 255), width=max(1, int(2 * s)))
            cx, cy, r = x + 34 * s, y + h / 2, 15 * s
            d.polygon(((cx, cy - r), (cx + r * 1.1, cy + r * .85), (cx - r * 1.1, cy + r * .85)), fill=(*col, 255))
            d.text((cx, cy + r * .2), "!", font=self.font(18), fill=(24, 8, 20, 255), anchor="mm")
            T(x + 66 * s, y + 9 * s, name, size, col)
            T(x + 66 * s, y + (size + 13) * s, when, 19, INK)
            y += h + 12 * s

        # hourly graph
        gx0, gx1 = m, (W * .60 if self.wide else W - m)
        gy0, gy1 = hz + 66 * s, hz + 152 * s
        if len(hours) > 3:
            t0, t1 = hours[0]["time"], hours[-1]["time"]
            X = lambda t: gx0 + 24 * s + (t - t0) / (t1 - t0) * (gx1 - gx0 - 48 * s)
            self.graph = (X(t0), X(t1), hz + 20 * s, gy1 + 4 * s, t0, t1)
            temps = [h["temperature_2m"] for h in hours]
            lo, hi = min(temps), max(temps)
            span = max(4.0, hi - lo)
            Y = lambda v: gy1 - 30 * s - (v - lo) / span * (gy1 - gy0 - 40 * s)
            step = (X(hours[1]["time"]) - X(t0))
            for h in hours:                     # chance of rain or snow
                pr = (h["precipitation_probability"] or 0) / 100
                if pr > .04:
                    x = X(h["time"])
                    snow = icon_kind(h["weather_code"]) == "snow"
                    d.rectangle((x - step * .36, gy1 - pr * (gy1 - gy0) * .9, x + step * .36, gy1),
                                fill=(*((226, 226, 255) if snow else BLUE), int(50 + 90 * pr)))
            big = Image.new("RGBA", (W * 2, int(H * .28) * 2))          # smooth curve: drawn at double size
            b, oy = ImageDraw.Draw(big), int(hz)
            pts = [(X(h["time"]) * 2, (Y(h["temperature_2m"]) - oy) * 2) for h in hours]
            b.line(pts, fill=(*PINK, 90), width=int(11 * s), joint="curve")
            b.line(pts, fill=(*PINK, 255), width=int(5 * s), joint="curve")
            im.alpha_composite(big.resize((W, int(H * .28)), Image.LANCZOS), (0, oy))
            d = ImageDraw.Draw(im)
            for h in hours:
                lt = time.localtime(h["time"])
                if lt.tm_hour % 3 == 0:
                    x, v = X(h["time"]), h["temperature_2m"]
                    T(x, Y(v) - 8 * s, f"{v:.0f}°", 20, INK, "ms")
                    T(x, gy1 + 6 * s, f"{lt.tm_hour:02d}h", 17, DIM, "ma")
                    ic = self.icon(icon_kind(h["weather_code"]), 40, not h["is_day"])
                    im.alpha_composite(ic, (int(x - ic.width / 2), int(hz + 16 * s)))

        # next days
        days = [x for x in fc.daily if x["time"] + 86400 > time.time()][1:6]
        dx0, dx1 = (W * .635, W - m) if self.wide else (m, W - m)
        dy = hz + (14 if self.wide else 205) * s
        for i, q in enumerate(days):
            x = dx0 + (i + .5) * (dx1 - dx0) / len(days)
            T(x, dy, time.strftime("%a", time.localtime(q["time"] + 43200)).upper(), 21, DIM, "ma")
            ic = self.icon(icon_kind(q["weather_code"]), 62, False)
            im.alpha_composite(ic, (int(x - ic.width / 2), int(dy + 26 * s)))
            T(x, dy + 92 * s, f"{q['temperature_2m_max']:.0f}°", 28, INK, "ma")
            T(x, dy + 126 * s, f"{q['temperature_2m_min']:.0f}°", 20, DIM, "ma")
            snow, wet = q["snowfall_sum"] or 0, q["precipitation_sum"] or 0
            txt = f"{snow:.0f} cm" if snow >= 1 else f"{wet:.0f} mm" if wet >= 1 else ""
            T(x, dy + 151 * s, txt, 17, BLUE, "ma")

        # one line of details
        e, bits = self.extra(), []
        if fc.daily:
            hm = lambda t: time.strftime("%H:%M", time.localtime(t))
            bits.append(("SUN", f"{hm(fc.daily[0]['sunrise'])}-{hm(fc.daily[0]['sunset'])}"))
        if "moon" in e:
            bits.append(("MOON", e["moon"]))
        if fc.daily and fc.daily[0]["uv_index_max"] is not None:
            bits.append(("UV", f"{fc.daily[0]['uv_index_max']:.0f}"))
        if fc.aqi is not None:
            word = "good" if fc.aqi <= 50 else "moderate" if fc.aqi <= 100 else "poor"
            bits.append(("AIR", f"{fc.aqi:.0f} {word}"))
        if fc.kp_max is not None:
            word = "likely" if fc.kp_max >= 5 else "possible" if fc.kp_max >= 4 else "unlikely"
            bits.append(("AURORA 24H", f"Kp {fc.kp_max:.0f} {word}"))
        if fc.wind:
            bits.append(("SOLAR WIND", f"{fc.wind:.0f} km/s"))
        rows = [bits] if self.wide else [bits[:3], bits[3:]]
        y = hz + (200 if self.wide else 395) * s
        for row in rows:
            f, gap = self.font(18), 34 * s
            w = sum(d.textlength(a + " " + b, font=f) + gap for a, b in row) - gap
            x = W / 2 - w / 2
            for a, b in row:
                T(x, y, a, 18, DIM)
                x += d.textlength(a + " ", font=f)
                T(x, y, b, 18, INK)
                x += d.textlength(b, font=f) + gap
            y += 32 * s

        # soft dark halo behind everything, plus shade behind the clock and temperature
        q = 4
        halo = im.getchannel("A").resize((W // q, H // q), Image.BOX).filter(ImageFilter.GaussianBlur(3 * s))
        halo = halo.point(lambda v: min(150, int(v * 1.5)))
        shade = Image.new("L", halo.size)
        sd = ImageDraw.Draw(shade)
        for x0 in (-60, W - 470 * s):
            sd.ellipse((x0 / q, -70 * s / q, (x0 + 530 * s) / q, 235 * s / q), fill=105)
        shade = shade.filter(ImageFilter.GaussianBlur(26 * s))
        back = Image.new("RGBA", halo.size, (8, 2, 12, 0))
        back.putalpha(Image.eval(Image.merge("L", (halo,)), lambda v: v))
        under = Image.new("RGBA", halo.size, (8, 2, 12, 0))
        under.putalpha(shade)
        under.alpha_composite(back)
        out = under.resize((W, H), Image.BILINEAR)
        out.alpha_composite(im)
        return out.convert("RGBa").tobytes()       # colour already times opacity
