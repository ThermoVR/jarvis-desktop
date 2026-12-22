#!/usr/bin/python3
"""Living sky wallpaper, GPU version.  Based on jarvis-desktop (MIT), without the face or voice parts.

The GPU works out every pixel, cloud, star, raindrop, snowflake and aurora ray in shaders. Python only
fetches live data and sends a few numbers per frame. sky.py supplies the astronomy and space weather.

Location: ~/.config/sky-wallpaper/location.conf  ("LAT LON").
Env: SKY_FPS (30), SKY_PANEL=0 hides the forecast panel, SKY_HUD=0 hides all text, SKY_SHOT=f.png saves a frame and exits, SKY_BENCH=secs
Tests: SKY_CLOUDS=low,mid,high (0-100), FACE_WEATHER=rain|snow|storm[:0..1], FACE_SKY_TIME, FACE_AURORA,
       FACE_METEORS, FACE_ISS=1, FACE_VITALS
       SKY_UV=0-11, SKY_AQI=0-300, SKY_SOLARWIND=km/s, SKY_KPMAX=0-9, SKY_SNOW=metres, SKY_ICE=0-1
Time-lapse of the next 24 h of the real forecast: start with SKY_DEMO=1, or send the running one SIGUSR1.
"""
import json
import math
import os
import random
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import glfw
import moderngl
import numpy as np

import sky
from panel import Forecast, Panel

FPS = float(os.environ.get("SKY_FPS", "30"))
HUD = os.environ.get("SKY_HUD", "1") != "0"
PANEL = HUD and os.environ.get("SKY_PANEL", "1") != "0"
TRAVEL = sky._env_float("SKY_TRAVEL")                      # testing: freeze the floor at this distance
DEMO_SECS = float(os.environ.get("SKY_DEMO_SECS", "72"))
SHOT, BENCH = os.environ.get("SKY_SHOT"), float(os.environ.get("SKY_BENCH", "0"))
CONF = Path(os.environ.get("SKY_CONF") or Path.home() / ".config/sky-wallpaper/location.conf")
sky.CACHE = Path.home() / ".cache/sky-wallpaper"
TAU = 2 * math.pi
N_RAIN, N_SNOW = 700, 500
CLOUD_DIV = float(os.environ.get("SKY_CLOUD_DIV", "2"))       # clouds at 1/2 resolution
CLOUD_EVERY = int(os.environ.get("SKY_CLOUD_EVERY", "2"))    # and redrawn every 2nd frame
SEC = np.array((180, 25, 45)) / 255
# measured on the shader's own noise: threshold that covers this share of the visible sky, per layer
COVER = (0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .97, 1)
THR = ((.70, .625, .583, .530, .490, .454, .420, .385, .348, .307, .254, .189, .05),     # low
       (.68, .609, .565, .507, .464, .427, .392, .358, .322, .283, .231, .167, .03),     # middle
       (.66, .582, .536, .476, .432, .393, .356, .319, .280, .235, .174, .098, -.05))    # high

WMO = {0: ("clear", 0, "CLEAR"), 1: ("clear", 0, "MOSTLY CLEAR"), 2: ("clear", 0, "PARTLY CLOUDY"),
       3: ("clear", 0, "OVERCAST"), 45: ("clear", 0, "FOG"), 48: ("clear", 0, "FREEZING FOG"),
       51: ("rain", .25, "LIGHT DRIZZLE"), 53: ("rain", .35, "DRIZZLE"), 55: ("rain", .5, "HEAVY DRIZZLE"),
       56: ("rain", .3, "FREEZING DRIZZLE"), 57: ("rain", .5, "FREEZING DRIZZLE"),
       61: ("rain", .4, "LIGHT RAIN"), 63: ("rain", .65, "RAIN"), 65: ("rain", 1, "HEAVY RAIN"),
       66: ("rain", .4, "FREEZING RAIN"), 67: ("rain", .9, "FREEZING RAIN"),
       71: ("snow", .35, "LIGHT SNOW"), 73: ("snow", .65, "SNOW"), 75: ("snow", 1, "HEAVY SNOW"),
       77: ("snow", .3, "SNOW GRAINS"), 80: ("rain", .45, "SHOWERS"), 81: ("rain", .7, "SHOWERS"),
       82: ("rain", 1, "VIOLENT SHOWERS"), 85: ("snow", .5, "SNOW SHOWERS"), 86: ("snow", 1, "SNOW SHOWERS"),
       95: ("storm", .8, "THUNDERSTORM"), 96: ("storm", .9, "THUNDERSTORM + HAIL"),
       99: ("storm", 1, "THUNDERSTORM + HAIL")}


def location():
    try:
        n = " ".join(l.split("#")[0] for l in CONF.read_text().splitlines()).replace(",", " ").split()
        return float(n[0]), float(n[1])
    except (OSError, IndexError, ValueError):
        return None


class Weather:
    """Live weather from Open-Meteo, refreshed every 10 minutes."""

    def __init__(self):
        self.kind, self.level, self.wind_x, self.speed = "clear", 0.0, 0.3, 10.0
        self.temp, self.label, self.cloud, self.layers = None, "", 0.0, (0.0, 0.0, 0.0)
        self.fog, self.ready = 0.0, False
        self.force = os.environ.get("FACE_WEATHER")
        self.force_clouds = os.environ.get("SKY_CLOUDS")
        self._forced()
        threading.Thread(target=self._loop, daemon=True).start()

    def _forced(self):
        if self.force:
            kind, _, lvl = self.force.partition(":")
            self.kind, self.level = kind, float(lvl or 0.8) if kind != "clear" else 0.0
            self.label = f"{kind.upper()} (TEST)"
        if self.force_clouds:
            v = [float(x) / 100 for x in self.force_clouds.split(",")]
            self.layers = tuple((v + [0, 0])[:3])
            self.cloud = 1 - math.prod(1 - x for x in self.layers)

    def _loop(self):
        while True:
            delay, loc = 600, location()
            if loc:
                try:
                    self._fetch(*loc)
                except Exception as e:
                    print("weather fetch failed:", e, flush=True)
                    delay = 120
            else:
                delay = 30
            time.sleep(delay)

    def _fetch(self, lat, lon):
        url = (f"https://api.open-meteo.com/v1/forecast?latitude={lat:.2f}&longitude={lon:.2f}&current="
               "temperature_2m,precipitation,weather_code,wind_speed_10m,wind_direction_10m,"
               "cloud_cover,cloud_cover_low,cloud_cover_mid,cloud_cover_high")
        with urllib.request.urlopen(url, timeout=15) as r:
            cur = json.load(r)["current"]
        code = int(cur["weather_code"])
        kind, lvl, label = WMO.get(code, ("clear", 0, f"CODE {code}"))
        if kind != "clear":
            lvl = max(lvl, min(1.0, (cur.get("precipitation") or 0) / 6))
        self.speed = cur["wind_speed_10m"]
        self.wind_x = -math.sin(math.radians(cur["wind_direction_10m"])) * min(1.0, self.speed / 50)
        self.temp, self.kind, self.level, self.label = cur["temperature_2m"], kind, lvl, label
        self.fog = 1.0 if code in (45, 48) else 0.0
        total = (cur.get("cloud_cover") or 0) / 100
        lay = [(cur.get("cloud_cover_" + n) or 0) / 100 for n in ("low", "mid", "high")]
        if total > 0.05 and max(lay) < 0.02:          # layers missing: use the total
            lay = [total, 0, 0]
        self.cloud, self.layers = total, tuple(lay)
        self._forced()
        self.ready = True
        print(f"weather: {label} {self.temp}C wind={self.speed}km/h cloud={total:.0%} "
              f"low/mid/high={'/'.join(f'{x:.0%}' for x in lay)}", flush=True)


COMMON = """#version 330
uniform vec2 res; uniform float u, hz, flash, pk;
uint uh(uvec2 v){ v = v*1664525u + 1013904223u; v.x += v.y*1664525u; v.y += v.x*1664525u;
  v ^= v>>16u; v.x += v.y*1664525u; v.y += v.x*1664525u; v ^= v>>16u; return v.x; }
float h2(ivec2 p){ return float(uh(uvec2(p)) >> 8u) / 16777215.0; }
"""
QUAD_VS = """#version 330
void main(){ gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1)*4.0 - 1.0, 0.0, 1.0); }"""

NOISE = """float vn(vec2 p){                                   // value noise, repeats every 256 cells
  ivec2 i = ivec2(floor(p)); vec2 f = fract(p); f = f*f*(3.0-2.0*f);
  #define N(a) h2((i+a) & 255)
  return mix(mix(N(ivec2(0,0)),N(ivec2(1,0)),f.x), mix(N(ivec2(0,1)),N(ivec2(1,1)),f.x), f.y); }
"""
SKY_FS = COMMON + NOISE + """
uniform sampler2D clouds; uniform float cloud_on;
uniform vec3 top_c, hor_c, floor_c; uniform float grid, floor_k, hor_k;
uniform vec3 sun; uniform float sun_k;             // x, y, radius
uniform vec4 moon; uniform float moon_k, moon_dark; // x, y, radius, phase angle
uniform float star_k, twinkle; uniform float aur_k; uniform vec4 aph; uniform vec3 aph2;
uniform float travel, fog, ground, ice, uvk, rayph, haze, chance, day, gold_k; uniform vec3 gold_c, marks;
out vec4 frag;

vec3 aurora(vec2 p){
  vec3 c = vec3(0.0); float xx = p.x/res.x;
  for(int b=0;b<2;b++){
    float fb = float(b);
    float base = hz*(0.42+0.12*fb) + hz*0.06*sin(xx*6.5+aph.x+fb*2.1) + hz*0.025*sin(xx*17.0-aph.y);
    float n = 0.5+0.5*sin(xx*23.0+aph.z+fb*3.0)*sin(xx*9.0-aph.w+fb);
    float h = hz*(0.12+0.28*n)*(0.6+0.4*aur_k);
    float v = (base-p.y)/h; if(v < -0.12 || v > 1.3) continue;
    float lx = xx*mix(60.0,42.0,fb) + v*0.35*sin(aph2.x+xx*12.0);
    float r = 0.25 + 0.75*vn(vec2(lx*1.6, aph2.y+fb*9.0))*(0.45+0.9*vn(vec2(lx*4.3, 40.0+aph2.z)));
    float prof = smoothstep(-0.1,0.05,v)*exp(-2.1*max(v,0.0))*smoothstep(1.3,0.6,v);
    vec3 col = mix(vec3(0.33,1.0,0.6), vec3(0.16,0.78,0.75), smoothstep(0.1,0.5,v));
    col = mix(col, vec3(0.67,0.35,1.0), smoothstep(0.35,0.9,v));
    c += col*prof*r*(b==0?0.85:0.55);
  }
  return c*aur_k; }

void main(){
  vec2 p = vec2(gl_FragCoord.x, res.y-gl_FragCoord.y);
  vec3 c;
  if(p.y < hz){
    float e = 1.0 - p.y/hz;                         // 0 horizon .. 1 top
    vec3 sky = mix(top_c, hor_c, pow(1.0-e, 2.2));
    c = sky;
    // stars: one per cell at most
    if(star_k > 0.01){
      float cs = 52.0*u; ivec2 id = ivec2(floor(p/cs)); float r0 = h2(id+ivec2(900,0));
      if(r0 < 0.62){
        vec2 q = (vec2(id)+0.12+0.76*vec2(h2(id+ivec2(0,700)), h2(id+ivec2(300,300))))*cs;
        float m = h2(id+ivec2(50,1200)), rad = u*(0.8+1.7*m*m*m), d = length(p-q);
        float tw = 0.72+0.28*sin(twinkle*(1.0+floor(3.0*r0*1.6))+m*60.0);
        c += vec3(0.88,0.84,1.0)*(smoothstep(rad+0.7,rad-0.7,d)*(0.35+0.65*m)+0.1*m*exp(-d/(2.6*rad)))
             *tw*star_k*smoothstep(0.0,0.12,e);
      }
    }
    // moon
    float md = length(p-moon.xy);
    if(moon_k > 0.0 && md < moon.z*7.0){
      vec2 n = (p-moon.xy)/moon.z; float lim = sqrt(max(0.0,1.0-n.y*n.y)), side = sin(moon.w)>0.0?1.0:-1.0;
      float illum = 0.5-0.5*cos(moon.w), aa = 1.2/moon.z, disc = smoothstep(1.0+aa,1.0-aa,md/moon.z);
      float lit = disc*smoothstep(-aa*1.5,aa*1.5, n.x*side-cos(moon.w)*lim);
      c = mix(c, mix(sky,vec3(0.27,0.24,0.43),0.4), disc*moon_dark);
      float crater = 0.90+0.10*smoothstep(0.3,0.7,vn(n*2.3+80.0)*0.6+vn(n*6.0+30.0)*0.4);
      c = mix(c, vec3(0.92,0.90,1.0)*crater, lit*moon_k);
      c += vec3(0.47,0.43,0.75)*0.34*moon_k*moon_dark*(0.3+illum)*exp(-max(md/moon.z-1.0,0.0)*0.95)*(1.0-disc);
    }
    // sun: soft glow and striped disc
    float sd = length(p-sun.xy)/sun.z;
    if(sun_k > 0.0){
      c += vec3(1.0,0.30,0.42)*sun_k*(0.34*exp(-max(sd-1.0,0.0)*1.5)+0.10*exp(-max(sd-1.0,0.0)*0.45));
      float q = (p.y-(sun.y-sun.z))/(2.0*sun.z), sl = q*11.0, fa = floor(sl)/11.0;
      float gap = max(0.0,(fa-0.4)*0.55)*2.2, aw = 11.0/(2.0*sun.z);
      float on = gap > 0.0 ? smoothstep(gap-aw,gap+aw,fract(sl)) : 1.0;
      c = mix(c, mix(vec3(1.0,0.84,0.35),vec3(1.0,0.12,0.47),q), smoothstep(1.0+1.2/sun.z,1.0-1.2/sun.z,sd)*on*sun_k);
    }
    // UV: rays around the sun
    if(uvk > 0.01 && sun_k > 0.0){
      vec2 v = p-sun.xy; float an = atan(v.y,v.x);
      float ry = pow(0.5+0.5*sin(an*14.0+rayph),3.0)+0.8*pow(0.5+0.5*sin(an*9.0-rayph+1.0),4.0);
      c += vec3(1.0,0.74,0.46)*uvk*ry*0.42*sun_k*smoothstep(0.95,1.2,sd)*exp(-max(sd-1.0,0.0)*mix(1.5,0.38,uvk));
    }
    // sunrise and sunset light, and a soft marker where each happens today
    c += gold_c*gold_k*exp(-pow(e*3.0,1.3))*exp(-abs(p.x-sun.x)/(0.34*res.x));
    float up = exp(-(hz-p.y)/(46.0*u));
    c += marks.z*up*(vec3(1.0,0.72,0.30)*exp(-abs(p.x-marks.x)/(11.0*u))+vec3(0.85,0.25,1.0)*exp(-abs(p.x-marks.y)/(11.0*u)));
    // northern lights chance: green glow low on the horizon
    if(chance > 0.01) c += vec3(0.10,0.80,0.45)*chance*0.34*exp(-e*6.5)*(0.45+0.75*vn(vec2(p.x/res.x*7.0+aph2.y*0.4,aph2.z*0.3)));
    if(aur_k > 0.01) c += aurora(p);
    if(cloud_on > 0.5){ vec4 k = texture(clouds, vec2(p.x/res.x, 1.0-p.y/hz)); c = c*(1.0-k.a)+k.rgb; }
    c = mix(c, vec3(0.46,0.29,0.14)*(0.22+0.78*day), haze*exp(-e*mix(6.0,2.0,haze)));  // air quality
    c = mix(c, hor_c*0.8+vec3(0.03), fog*(0.35+0.5*(1.0-e)));
    c += vec3(0.14,0.03,0.08)*flash;
    c += floor_c*hor_k*0.8*exp(-(hz-p.y)/(7.0*u));   // horizon glow
  } else {
    float s = (p.y-hz)/(res.y-hz), f = pow(s, 1.0/2.2);
    c = vec3(0.012,0.004,0.024) + vec3(0.09,0.02,0.05)*flash;
    float gy = f*14.0-grid, wy = max(fwidth(f*14.0),1e-4), dy = abs(fract(gy+0.5)-0.5)/wy;
    float lx = (p.x-res.x*0.5)/(res.x*(0.02+0.14*s)), wx = 1.0/(res.x*(0.02+0.14*s)), dx = abs(fract(lx+0.5)-0.5)/wx;
    float hw = max(0.8,u), near = smoothstep(0.0,0.05,s);
    c += floor_c*floor_k*(0.3+f)*(smoothstep(hw+0.8,hw-0.6,dy)+0.22*exp(-dy/(5.0*u)))*min(1.0,0.25/wy+near*0.3);
    if(abs(lx) < 24.5) c += vec3(0.227,0.047,0.086)*pk*(1.0+2.5*flash)*(smoothstep(hw+0.8,hw-0.6,dx)+0.2*exp(-dx/(5.0*u)));
    if(ground > 0.0){                                // snow on the ground: pale drifts over the grid
      vec2 g = vec2(lx*0.9, f*14.0-travel);
      c += vec3(0.30,0.30,0.42)*ground*smoothstep(0.42,0.85,vn(g+64.0)*0.65+vn(g*3.0+20.0)*0.35)*(0.25+0.75*s)*(0.35+0.65*near);
    }
    if(ice > 0.0){                                   // freezing rain: glazed grid with slow glints
      vec2 g = vec2(lx*5.0, (f*14.0-travel)*5.0); ivec2 id = ivec2(floor(g)); float r = h2(id & 255);
      float tw = pow(0.5+0.5*sin(twinkle*(1.0+floor(r*3.0))+r*40.0),6.0);
      c += vec3(0.55,0.85,1.0)*ice*near*(0.05+0.10*vn(g*0.4)+step(0.80,r)*tw*0.9*smoothstep(0.45,0.0,length(fract(g)-0.5)));
    }
    c += marks.z*0.5*exp(-(p.y-hz)/(16.0*u))*(vec3(1.0,0.72,0.30)*exp(-abs(p.x-marks.x)/(16.0*u))+vec3(0.85,0.25,1.0)*exp(-abs(p.x-marks.y)/(16.0*u)));
    c += floor_c*hor_k*exp(-(p.y-hz)/(9.0*u));
    c += vec3(1.0,0.25,0.35)*sun_k*0.10*exp(-abs(p.x-sun.x)/(sun.z*1.4))*exp(-s*3.0);  // sun on the floor
    c = mix(c, hor_c*0.6, fog*0.45*exp(-s*3.0));
  }
  c *= pk;
  if(mod(floor(p.y), max(3.0,floor(4.0*u))) < 1.0) c *= 0.55;                          // scanlines
  c += (h2(ivec2(gl_FragCoord.xy))-0.5)/255.0;                                         // no banding
  frag = vec4(c, 1.0);
}"""

# Clouds are the heavy part: drawn at a lower resolution into a texture (colour already times opacity)
CLOUD_FS = COMMON + NOISE + """
uniform vec2 csize; uniform vec3 hor_c, sun; uniform vec4 moon; uniform float sun_k, moon_k, moon_dark, aur_k;
uniform vec3 cthr, cveil, coff; uniform float cmorph, day;
out vec4 frag;
float fbm(vec2 p){ float s = 0.0, a = 0.5;
  for(int i=0;i<OCT;i++){ s += a*vn(p); p = p*2.0 + vec2(37.0, 17.0 + cmorph*float(i & 1)); a *= 0.5; }
  return s; }
void main(){
    vec2 p = vec2(gl_FragCoord.x/csize.x*res.x, (1.0-gl_FragCoord.y/csize.y)*hz);
    float e = 1.0-p.y/hz; vec4 o = vec4(0.0);
    // clouds: three layers on flat planes, so they shrink toward the horizon; high first, low in front
    float sx = (p.x-res.x*0.5)/hz;
    float glow = sun_k*exp(-length((p-sun.xy)*vec2(0.8,1.3))/hz*2.2);
    float mglow = moon_k*moon_dark*exp(-length(p-moon.xy)/hz*4.0);
    for(int l=2;l>=0;l--){
      if(cthr[l] > 1.5) continue;
      float inv = 1.0/(e*(l==0?1.0:0.8)+(l==0?0.20:0.26));
      vec2 q = vec2(sx*inv*(l==2?0.9:1.5) + coff[l], inv*(l==2?4.2:2.6) + float(l)*71.0);
      if(l == 2) q.x += 0.35*q.y;
      float n = fbm(q);
      float wd = l==2 ? 0.26 : (l==1 ? 0.17 : 0.13);
      float a = smoothstep(cthr[l], cthr[l]+wd, n);
      float body = clamp((n-cthr[l])/0.34,0.0,1.0);
      a = max(a, cveil[l]*(0.75+0.5*n));
      a = clamp(a*(l==2?0.42:(l==1?0.72:0.92)),0.0,0.97)*smoothstep(0.0,0.10,e+0.02);
      if(a < 0.004) continue;
      // light: cheap slope toward the light, bright rims, darker thick middles
      float s2 = vn(q*2.0+vec2(37.0,17.0)+vec2(0.30*clamp((sun.x-p.x)/(0.35*res.x),-1.0,1.0),0.35));
      float lift = clamp(0.5+(n-s2)*0.9,0.0,1.0);
      vec3 base = mix(vec3(0.050,0.030,0.085), mix(hor_c,vec3(0.30,0.20,0.36),0.45), day);
      vec3 lite = mix(vec3(0.125,0.095,0.19), mix(hor_c*1.5,vec3(0.86,0.62,0.76),0.45), day);
      vec3 cc = mix(lite, base, body*(l==0?0.85:0.5)); cc = mix(cc, lite, lift*0.35);
      cc += vec3(1.0,0.42,0.42)*glow*(1.0-body*0.75)*1.0;
      cc += vec3(0.45,0.42,0.62)*mglow*(1.0-body*0.7);
      cc += vec3(0.15,0.85,0.5)*aur_k*0.05*(1.0-body);
      cc += vec3(0.62,0.46,0.74)*flash*(0.10+0.42*lift);
      o = vec4(cc*a, a) + o*(1.0-a);
    }
    frag = o;
}"""

PART_FS = """#version 330
in vec2 q; flat in vec3 col; flat in float shape; out vec4 frag;
void main(){
  float a;
  if(shape < 0.5){ float d = abs(q.x); a = (smoothstep(0.45,0.1,d)+0.22*(1.0-d))*smoothstep(0.0,0.7,q.y)*smoothstep(1.0,0.97,q.y); }
  else if(shape < 1.5){ float d = length(q); a = smoothstep(0.16,0.05,abs(d-0.82)); }
  else { float d = abs(q.x)*1.45+abs(q.y); a = smoothstep(0.62,0.45,d)+0.25*max(0.0,1.0-length(q)); }
  if(mod(floor(gl_FragCoord.y),4.0) < 1.0) a *= 0.55;
  frag = vec4(col*a, 0.0); }"""

RAIN_VS = COMMON + """
uniform float t, level, slant, count; uniform vec3 c_core; out vec2 q; flat out vec3 col; flat out float shape;
void main(){
  int id = gl_InstanceID/2; bool ring = (gl_InstanceID & 1) == 1;
  float d = pow(h2(ivec2(id,1)),1.4), speed = res.y*(1.0+1.7*d), len = res.y*(0.02+0.065*d);
  float gy = hz+(res.y-hz)*pow(d,1.5), fall = (gy+len)/speed, wait = 0.42+0.5*h2(ivec2(id,2)), cyc = fall+wait;
  float ph = t/cyc+h2(ivec2(id,3)); int k = int(floor(ph)); float a = fract(ph)*cyc;
  float xl = res.x*(-0.05+1.1*h2(ivec2(id,k+10)));
  float on = clamp(level*count-float(id),0.0,1.0), b = 0.3+0.7*d;
  vec2 v = vec2(gl_VertexID & 1, gl_VertexID >> 1), pos = vec2(-9999.0); shape = 0.0;
  if(!ring && a < fall && on > 0.0){
    float y1 = a*speed, w = u*(1.6+3.2*d); q = vec2(v.x*2.0-1.0, v.y);
    float y = min(y1-len*(1.0-v.y), gy);
    pos = vec2(xl-(gy-y)*slant+q.x*w, y); col = c_core*b*on*0.95;
  } else if(ring && a >= fall && a < fall+0.42 && d > 0.3 && h2(ivec2(id,k+5000)) < 0.6){
    float f = (a-fall)/0.42, r = u*(8.0+30.0*d)*(0.25+0.75*pow(f,0.6))*1.2; shape = 1.0;
    q = v*2.0-1.0; pos = vec2(xl,gy)+q*r*vec2(1.0,0.22); col = c_core*on*0.8*pow(1.0-f,1.5);
  }
  gl_Position = vec4(pos.x/res.x*2.0-1.0, 1.0-pos.y/res.y*2.0, 0.0, 1.0); }"""

SNOW_VS = COMMON + """
uniform float t, level, slant, count; uniform vec3 c_core; out vec2 q; flat out vec3 col; flat out float shape;
void main(){
  int id = gl_InstanceID; float d = pow(h2(ivec2(id,21)),1.3), sp = res.y*(0.04+0.1*d), s0 = max(0.002,pow(d,1.7));
  float gy = hz+(res.y-hz)*s0, fall = (gy+20.0*u)/sp, cyc = fall+5.0;
  float ph = t/cyc+h2(ivec2(id,22)); int k = int(floor(ph)); float a = fract(ph)*cyc;
  float pp = h2(ivec2(id,23))*6.283, xl = res.x*(-0.1+1.2*h2(ivec2(id,k+30))), af = min(a,fall);
  float x = xl-(fall-af)*slant*120.0*u*(0.4+d)+sin(af*1.1+pp)*23.0*u*(0.4+d), y = -20.0*u+af*sp;
  float size = u*(3.2+8.0*d), fade = 1.0;
  if(a > fall){
    float lane = (x-res.x*0.5)/(res.x*(0.02+0.14*s0)), s = pow(pow(s0,1.0/2.2)+0.6/14.0*(a-fall),2.2);
    x = res.x*0.5+lane*res.x*(0.02+0.14*s); y = hz+(res.y-hz)*s; size *= 0.8+0.6*s; fade = 1.0-(a-fall)/5.0; }
  float on = clamp(level*count-float(id),0.0,1.0);
  shape = 2.0; q = vec2(gl_VertexID & 1, gl_VertexID >> 1)*2.0-1.0; col = c_core*(0.3+0.7*d)*on*fade;
  vec2 pos = on > 0.0 ? vec2(x,y)+q*size*1.7 : vec2(-9999.0);
  gl_Position = vec4(pos.x/res.x*2.0-1.0, 1.0-pos.y/res.y*2.0, 0.0, 1.0); }"""

WIND_VS = COMMON + """
uniform float ph, dirx, len, k; out vec2 q; flat out vec3 col; flat out float shape;
void main(){                                          // solar wind: fine streaks flowing away from the sun
  int id = gl_InstanceID; float d = h2(ivec2(id,51)), a = h2(ivec2(id,52));
  float f = fract(a+ph*(0.5+d)), x = dirx > 0.0 ? f : 1.0-f; x = (x*1.2-0.1)*res.x;
  float y = hz*(0.03+0.80*h2(ivec2(id,53)))+sin(f*9.0+a*20.0)*10.0*u, L = len*(0.5+d);
  vec2 v = vec2(gl_VertexID & 1, gl_VertexID >> 1); shape = 0.0; q = vec2(v.x*2.0-1.0, v.y);
  col = mix(vec3(0.55,0.60,1.0),vec3(1.0,0.70,0.90),a)*k*(0.35+0.65*d);
  vec2 pos = vec2(x+dirx*L*(v.y-0.5), y+q.x*u*(1.0+1.6*d));
  gl_Position = vec4(pos.x/res.x*2.0-1.0, 1.0-pos.y/res.y*2.0, 0.0, 1.0); }"""

SEG_VS = """#version 330
uniform vec2 res; in vec4 seg; in float w; in vec3 c; out vec2 p; flat out vec4 s; flat out float hw; flat out vec3 col;
void main(){ vec2 d = seg.zw-seg.xy; float L = length(d); d = L > 0.01 ? d/L : vec2(1,0); vec2 n = vec2(-d.y,d.x);
  float r = w*5.0+2.0; vec2 v = vec2(gl_VertexID & 1, gl_VertexID >> 1)*2.0-1.0;
  p = (v.x < 0.0 ? seg.xy : seg.zw)+d*v.x*r+n*v.y*r; s = seg; hw = w; col = c;
  gl_Position = vec4(p.x/res.x*2.0-1.0, 1.0-p.y/res.y*2.0, 0.0, 1.0); }"""
SEG_FS = """#version 330
in vec2 p; flat in vec4 s; flat in float hw; flat in vec3 col; out vec4 frag;
void main(){ vec2 a = p-s.xy, b = s.zw-s.xy; float h = clamp(dot(a,b)/max(dot(b,b),1e-4),0.0,1.0), d = length(a-b*h);
  float g = max(0.0,1.0-d/(hw*5.0+2.0)); frag = vec4(col*(smoothstep(hw+0.7,hw-0.7,d)+0.25*g*g), 0.0); }"""
TEXT_VS = """#version 330
uniform vec2 res; uniform vec4 box; out vec2 uv;
void main(){ uv = vec2(gl_VertexID & 1, gl_VertexID >> 1); vec2 p = box.xy+uv*box.zw;
  gl_Position = vec4(p.x/res.x*2.0-1.0, 1.0-p.y/res.y*2.0, 0.0, 1.0); }"""
TEXT_FS = """#version 330
uniform sampler2D tex; uniform vec3 col; in vec2 uv; out vec4 frag;
void main(){ frag = vec4(col*texture(tex, uv).r, 0.0); }"""


PIC_FS = """#version 330
uniform sampler2D tex; uniform float k; in vec2 uv; out vec4 frag;
void main(){ vec4 c = texture(tex, uv); if(c.a < 0.002) discard; frag = vec4(c.rgb*k, c.a); }"""


class Scene:
    def __init__(self, ctx, W, H):
        self.ctx, self.W, self.H, self.u, self.hz = ctx, W, H, min(W, H) / 1000, H * 0.72
        octaves = os.environ.get("SKY_OCTAVES", "5")
        self.p_sky = ctx.program(vertex_shader=QUAD_VS, fragment_shader=SKY_FS)
        self.p_cloud = ctx.program(vertex_shader=QUAD_VS, fragment_shader=CLOUD_FS.replace("OCT", octaves))
        cw, ch = max(16, int(W / CLOUD_DIV)), max(16, int(self.hz / CLOUD_DIV))
        self.cloud_tex = ctx.texture((cw, ch), 4, dtype="f2")
        self.cloud_tex.repeat_x = self.cloud_tex.repeat_y = False
        self.cloud_fbo = ctx.framebuffer([self.cloud_tex])
        self.frame_n = 0
        self.p_rain = ctx.program(vertex_shader=RAIN_VS, fragment_shader=PART_FS)
        self.p_snow = ctx.program(vertex_shader=SNOW_VS, fragment_shader=PART_FS)
        self.p_wind = ctx.program(vertex_shader=WIND_VS, fragment_shader=PART_FS)
        self.p_seg = ctx.program(vertex_shader=SEG_VS, fragment_shader=SEG_FS)
        self.p_text = ctx.program(vertex_shader=TEXT_VS, fragment_shader=TEXT_FS)
        self.p_pic = ctx.program(vertex_shader=TEXT_VS, fragment_shader=PIC_FS)
        self.va = {n: ctx.vertex_array(getattr(self, "p_" + n), []) for n in ("sky", "cloud", "rain", "snow", "text", "pic", "wind")}
        self.seg_buf = ctx.buffer(reserve=8 * 4 * 160, dynamic=True)
        self.va_seg = ctx.vertex_array(self.p_seg, [(self.seg_buf, "4f 1f 3f /i", "seg", "w", "c")])
        for p in (self.p_sky, self.p_cloud, self.p_rain, self.p_snow, self.p_seg, self.p_text, self.p_pic, self.p_wind):
            self.set(p, res=(W, H), u=self.u, hz=self.hz)
        self.set(self.p_cloud, csize=(cw, ch))
        self.set(self.p_rain, count=N_RAIN)
        self.set(self.p_snow, count=N_SNOW)
        self.wx, self.space, self.vit = Weather(), sky.SpaceData(), sky.Vitals()
        self.fc = Forecast(location)          # also feeds the time-lapse and the snow on the ground
        self.panel, self.panel_tex, self.demo_t0, self.demo_wait, self.ground = None, None, None, False, 0.0
        if PANEL:
            path = subprocess.run(["fc-match", "-f", "%{file}", "Monospace:bold"], capture_output=True, text=True).stdout.strip()
            self.panel = Panel(W, H, self.fc, path)
            self.panel.extra = self.panel_extra
        self.fx = dict(uv=0.0, haze=0.0, chance=0.0, ice=0.0, wind=0.0)
        self.wind_ph, self.marks, self.marks_day = 0.0, (-999.0, -999.0, 0.0), None
        self.t0 = self.last = time.monotonic()
        self.slow_t = -99.0
        self.rain = self.snow = self.flash = self.slant = self.aur = self.star = self.grid = self.fog = 0.0
        self.lay, self.off, self.morph, self.dir = [0.0] * 3, [random.uniform(0, 256) for _ in range(3)], random.uniform(0, 256), 1.0
        self.first = True
        self.sun_alt, self.sun, self.moon = -30.0, (0, 0), None
        self.bolt, self.next_bolt = None, time.monotonic() + 3
        self.meteors, self.next_meteor = [], time.monotonic() + 5
        self.trail, self.iss_told, self.aurora_told = [], False, 0.0
        self.texts, self.fonts = {}, {}

    @staticmethod
    def set(p, **kw):
        for k, v in kw.items():
            if k in p:                       # the compiler drops unused uniforms
                p[k].value = v

    def panel_extra(self):
        if not self.moon:
            return {}
        e = self.moon[3]
        name = ("new", "waxing crescent", "first quarter", "waxing gibbous", "full", "waning gibbous",
                "last quarter", "waning crescent")[int((e / TAU * 8 + .5) % 8)]
        return {"moon": f"{name} {(1 - math.cos(e)) * 50:.0f}%"}

    def demo(self, now):
        """Time-lapse: play the next 24 h of the forecast, then go back to live. -> simulated time or None"""
        if self.demo_wait and self.fc and self.fc.hourly:
            self.demo_wait, self.demo_t0 = False, now
            self.live = {k: getattr(self.wx, k) for k in ("kind", "level", "wind_x", "speed", "temp", "label", "cloud", "layers", "fog")}
            self.real_offset, self.real_test, sky.TEST_MODE = sky.TIME_OFFSET, sky.TEST_MODE, True
            print("time-lapse started", flush=True)
        if self.demo_t0 is None:
            return None
        f, start = (now - self.demo_t0) / DEMO_SECS, time.time()
        if f >= 1:
            self.demo_t0, sky.TIME_OFFSET, sky.TEST_MODE = None, self.real_offset, self.real_test
            for k, v in self.live.items():
                setattr(self.wx, k, v)
            print("time-lapse finished", flush=True)
            return None
        ts = start + f * 86400
        sky.TIME_OFFSET, h, w = f * 86400, self.fc.at(ts), self.wx
        w.kind, w.level, w.label = WMO.get(int(h["weather_code"]), ("clear", 0, ""))
        w.temp, w.speed, w.fog = h["temperature_2m"], h["wind_speed_10m"], 1.0 if h["weather_code"] in (45, 48) else 0.0
        w.wind_x = -math.sin(math.radians(h["wind_direction_10m"])) * min(1.0, w.speed / 50)
        w.layers = tuple(h["cloud_cover_" + n] / 100 for n in ("low", "mid", "high"))
        w.cloud = 1 - math.prod(1 - x for x in w.layers)
        return ts

    def sky_xy(self, alt, az):               # south in the middle, east left, west right
        a = (az % 360) - 180
        return self.W / 2 + a / 360 * self.W, self.hz - max(alt, -10) / 90 * self.hz * 0.95

    def slow(self, ts, loc):
        if loc:
            lat, lon = loc
            d = sky.days_j2000(ts)
            ra, dec, slam = sky.sun_radec(d)
            self.sun_alt, az = sky.alt_az(ra, dec, d, lat, lon)
            self.sun = self.sky_xy(self.sun_alt, az)
            ra, dec, mlam = sky.moon_radec(d)
            alt, az = sky.alt_az(ra, dec, d, lat, lon)
            self.moon = (alt, *self.sky_xy(alt, az), (mlam - slam) % TAU)
            # where the sun comes up and goes down today
            day = time.strftime("%j", time.localtime(ts))
            if day != self.marks_day:
                self.marks_day, prev, xs = day, None, {}
                noon = time.mktime(time.localtime(ts)[:3] + (12, 0, 0, 0, 0, -1))
                for i in range(-144, 145):
                    t5 = noon + i * 300
                    r5, d5, _ = sky.sun_radec(sky.days_j2000(t5))
                    al, az5 = sky.alt_az(r5, d5, sky.days_j2000(t5), lat, lon)
                    if prev is not None and (prev < -0.8) != (al < -0.8):
                        xs["rise" if al > prev else "set"] = self.sky_xy(0, az5)[0]
                    prev = al
                self.marks = (xs.get("rise", -9999.0), xs.get("set", -9999.0), 0.42)
            later = sky.sun_radec(sky.days_j2000(ts + 600))
            rising = sky.alt_az(later[0], later[1], sky.days_j2000(ts + 600), lat, lon)[0] > self.sun_alt
            self.gold = (max(0.0, 1 - abs(self.sun_alt + 1) / 8) * 0.34 * (1 - 0.6 * self.wx.cloud),
                         (1.0, 0.62, 0.42) if rising else (1.0, 0.34, 0.20))
            self.set(self.p_sky, gold_k=self.gold[0], gold_c=self.gold[1], marks=self.marks)
        cl = self.wx.cloud
        top, hor = sky.sky_palette(self.sun_alt)
        grey = lambda c: (sum(c) / 3 * 0.8,) * 2 + (sum(c) / 3 * 0.95,)
        top, hor = sky._mix(top, grey(top), cl * 0.55), sky._mix(hor, grey(hor), cl * 0.45)
        day = max(0.0, min(1.0, (self.sun_alt + 9) / 12))
        s = {"top_c": tuple(x / 255 for x in top), "hor_c": tuple(x / 255 for x in hor), "day": day}
        R = 0.085 * self.H
        up = self.sun_alt > -6 and self.sun[1] - R < self.hz
        s.update(sun=(*self.sun, R), sun_k=(1 - 0.35 * cl) if up and loc else 0.0)
        mk, dark = 0.0, max(0.0, min(1.0, (-self.sun_alt - 2) / 10))
        if self.moon and self.moon[0] > -3:
            mk = max(0.35, min(1.0, (6 - self.sun_alt) / 12))
            s["moon"] = (self.moon[1], self.moon[2], 0.032 * self.H, self.moon[3])
        s.update(moon_k=mk, moon_dark=dark if mk else 0.0)
        self.set(self.p_sky, **s)
        self.set(self.p_cloud, **s)

    def draw(self):
        now = time.monotonic()
        dt, t = min(0.1, now - self.last), now - self.t0
        self.last = now
        sim = self.demo(now)
        ts, loc, wx = sky.sky_now(), self.loc, self.wx
        if now - self.slow_t > (0.1 if sim else 2):
            self.slow_t, self.loc = now, location()
            self.slow(ts, self.loc)
            loc = self.loc
        ease = 1.0 if SHOT else min(1.0, dt * (0.6 if not self.first and not sim else 3))
        self.rain += ((wx.level if wx.kind in ("rain", "storm") else 0) - self.rain) * ease
        self.snow += ((wx.level if wx.kind == "snow" else 0) - self.snow) * ease
        self.slant += (wx.wind_x * 0.35 - self.slant) * ease
        self.fog += (wx.fog - self.fog) * ease
        # clouds: coverage per layer eases to the live value; always drifting sideways
        want = -1.0 if wx.wind_x < -0.02 else 1.0
        self.dir += (want - self.dir) * min(1.0, dt * 0.3)
        speed = (0.010 + 0.0011 * min(80.0, wx.speed)) * (6 if sim else 1)
        thr, veil = [], []
        for i in range(3):
            self.lay[i] += (wx.layers[i] - self.lay[i]) * min(1.0, ease * 0.5 if not SHOT else 1)
            c = self.lay[i]
            self.off[i] = (self.off[i] - self.dir * speed * (1.0, 0.6, 0.35)[i] * dt) % 256
            thr.append(9.0 if c < 0.015 else float(np.interp(c, COVER, THR[i])))
            veil.append(max(0.0, (c - 0.9) / 0.1) ** 1.5 * 0.9)
        self.morph = (self.morph + dt * 0.012) % 256
        cloud = 1 - math.prod(1 - x for x in self.lay)
        pk = self.vit.power_k()
        self.flash = self._storm(now, dt)
        dark = max(0.0, min(1.0, (-self.sun_alt - 8) / 6))
        kp = self.space.kp
        k2 = 1.0 if SHOT else min(1.0, dt * (3 if sim else 0.5))
        fc, env = self.fc, sky._env_float
        pick = lambda name, v: v if env(name) is None else env(name)
        hr = fc.at(ts) or {}
        depth = pick("SKY_SNOW", hr.get("snow_depth", 0) if sim else fc.now.get("snow_depth") or 0)
        aqi, wind = pick("SKY_AQI", fc.aqi or 0), pick("SKY_SOLARWIND", fc.wind or 0)
        want_fx = dict(uv=min(1.0, pick("SKY_UV", hr.get("uv_index", 0)) / 9) ** 0.7,
                       haze=min(0.9, max(0.0, (aqi - 35) / 165) ** 0.7),
                       chance=max(0.0, min(1.0, (pick("SKY_KPMAX", fc.kp_max or 0) - 2.7) / 3)) * dark * (1 - 0.6 * cloud),
                       ice=pick("SKY_ICE", 1.0 if "FREEZING" in wx.label and wx.kind == "rain" else 0.0),
                       wind=max(0.0, min(1.0, (wind - 250) / 550)) if wind else 0.0)
        for n, v in want_fx.items():
            self.fx[n] += (v - self.fx[n]) * k2
        fx = self.fx
        self.wind_ph = (self.wind_ph + dt * (0.006 + 0.05 * fx["wind"])) % 1024
        self.ground += (min(1.0, depth / 0.12) ** 0.5 * (depth > 0.004) - self.ground) * k2
        self.aur += (max(0.0, min(1.0, (kp - 3.3) / 3.5)) * dark - self.aur) * k2
        self.star += (max(0.0, min(1.0, (-self.sun_alt - 5) / 10)) * (1 - 0.5 * cloud) - self.star) * k2
        if kp >= 5 and dark > 0.5 and cloud < 0.6 and time.time() - self.aurora_told > 6 * 3600:
            self.aurora_told = time.time()
            sky.notify("Northern lights possible", f"Kp index {kp:.1f}. Go outside and look north!")
        self.grid = (self.grid + dt * 0.6 * self.vit.grid_speed()) % 256     # distance travelled, in rows
        if TRAVEL is not None:
            self.grid = TRAVEL
        breathe = 0.85 + 0.15 * math.sin(t * 1.3)
        fk, heat = 1 + 2.5 * self.flash, self.vit.heat()
        fc = SEC + (np.array((255, 130, 25)) / 255 - SEC) * heat
        self.set(self.p_sky, flash=self.flash, pk=pk, grid=self.grid % 1, travel=self.grid, floor_c=tuple(fc), floor_k=0.3 * fk,
                 hor_k=0.42 * breathe * fk, star_k=self.star, twinkle=(t * 1.3) % (TAU * 100), aur_k=self.aur,
                 aph=((t * .12) % TAU, (t * .3) % TAU, (t * .55) % TAU, (t * .21) % TAU),
                 aph2=((t * .4) % TAU, (t * .25) % 256, (t * .4) % 256), fog=self.fog, clouds=0, ground=self.ground, uvk=fx["uv"], haze=fx["haze"], chance=fx["chance"], ice=fx["ice"],
                 rayph=(t * 0.05) % TAU,
                 cloud_on=1.0 if min(thr) < 2 else 0.0)
        ctx = self.ctx
        ctx.disable(moderngl.BLEND)
        # clouds drift slowly: every second frame is enough, except during lightning
        if min(thr) < 2 and (self.frame_n % CLOUD_EVERY == 0 or self.flash):
            self.set(self.p_cloud, flash=self.flash, aur_k=self.aur, cthr=tuple(thr), cveil=tuple(veil),
                     coff=tuple(self.off), cmorph=self.morph)
            self.cloud_fbo.use()
            self.va["cloud"].render(moderngl.TRIANGLE_STRIP, vertices=3)
        self.frame_n += 1
        ctx.screen.use()
        self.cloud_tex.use(0)
        self.va["sky"].render(moderngl.TRIANGLE_STRIP, vertices=3)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        pt = t % 4096
        if wind:
            night = max(0.0, min(1.0, -self.sun_alt / 10))
            self.set(self.p_wind, ph=self.wind_ph, dirx=1.0 if self.sun[0] < self.W / 2 else -1.0,
                     len=(26 + 120 * fx["wind"]) * self.u, k=(0.16 + 0.34 * fx["wind"]) * (0.35 + 0.65 * night) * (1 - 0.75 * cloud) * pk)
            self.va["wind"].render(moderngl.TRIANGLE_STRIP, vertices=4, instances=int(24 + 150 * fx["wind"]))
        if self.rain > 0.005:
            core = (SEC + (np.array((.92, .94, 1)) - SEC) * 0.4) * 0.75 * pk
            self.set(self.p_rain, t=pt, level=self.rain, slant=self.slant, c_core=tuple(core))
            self.va["rain"].render(moderngl.TRIANGLE_STRIP, vertices=4, instances=2 * int(N_RAIN * self.rain + 1))
        if self.snow > 0.005:
            self.set(self.p_snow, t=pt, level=self.snow, slant=self.slant, c_core=(.85 * pk, .78 * pk, .84 * pk))
            self.va["snow"].render(moderngl.TRIANGLE_STRIP, vertices=4, instances=int(N_SNOW * self.snow + 1))
        segs = []
        self._bolt_segs(segs)
        self._meteors(now, ts, dark, cloud, pk, segs)
        self._iss(ts, loc, cloud, pk, segs)
        if segs:
            a = np.array(segs[:160], np.float32)
            self.seg_buf.write(a.tobytes())
            self.va_seg.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=len(a))
        if self.panel:
            self._panel(ts, wx, kp, pk, sim)
        elif HUD:
            s = time.strftime("%H:%M")
            if wx.label:
                s += f"  //  {wx.label}" + (f" {wx.temp:.0f}°C" if wx.temp is not None else "")
                s += f"  //  CLOUD {wx.cloud * 100:.0f}%"
            if kp:
                s += f"  //  KP {kp:.1f}"
            self.text("hud", s, self.W / 2, self.H * 0.925, 17, (.74 * pk, .47 * pk, .55 * pk), True)
        self.first = self.first and t < 6

    def _panel(self, ts, wx, kp, pk, sim):
        W, H, u, ctx = self.W, self.H, self.u, self.ctx
        px, self.panel.ready = self.panel.ready, None
        if px:
            if not self.panel_tex:
                self.panel_tex = ctx.texture((W, H), 4)
            self.panel_tex.write(px)
        if self.panel_tex:
            ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
            self.panel_tex.use(0)
            self.set(self.p_pic, box=(0, 0, W, H), tex=0, k=pk)
            self.va["pic"].render(moderngl.TRIANGLE_STRIP, vertices=4)
            ctx.blend_func = moderngl.ONE, moderngl.ONE
        ink, dim = (.95 * pk, .87 * pk, .91 * pk), (.78 * pk, .58 * pk, .67 * pk)
        lt = time.localtime(ts - ts % 900 if sim else ts)
        m = 44 * u
        self.text("clock", time.strftime("%H:%M", lt), m, 74 * u, 92, ink, 0)
        self.text("date", ("FORECAST  " if sim else "") + time.strftime("%A %d %B", lt).upper(), m + 4 * u, 146 * u, 23, dim, 0)
        if wx.temp is not None:
            now = self.fc.now
            self.text("temp", f"{wx.temp:.0f}°", W - m, 74 * u, 92, ink, 1)
            self.text("sky", wx.label, W - m, 146 * u, 23, ink, 1)
            if sim:
                s = f"WIND {wx.speed:.0f} KM/H   CLOUD {wx.cloud * 100:.0f}%"
            elif now:
                s = f"FEELS {now['apparent_temperature']:.0f}°  WIND {now['wind_speed_10m']:.0f} KM/H  HUM {now['relative_humidity_2m']:.0f}%"
            else:
                s = f"CLOUD {wx.cloud * 100:.0f}%"
            self.text("more", s, W - m, 178 * u, 19, dim, 1)
        if sim and self.panel.graph:                      # marker moving along the hourly graph
            x0, x1, y0, y1, t0, t1 = self.panel.graph
            x = x0 + max(0, min(1, (ts - t0) / (t1 - t0))) * (x1 - x0)
            self.seg_buf.write(np.array([(x, y0, x, y1, 1.0 * u, .9, .8, .85)], np.float32).tobytes())
            self.va_seg.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=1)

    def _storm(self, now, dt):
        W, H, hz = self.W, self.H, self.hz
        if self.wx.kind == "storm" and self.rain > 0.3 and now > self.next_bolt:
            self.next_bolt = now + random.uniform(5, 15)
            x, y = random.uniform(.1, .9) * W, -10.0
            pts = [(x, y)]
            while y < hz:
                y = min(hz, y + random.uniform(.04, .09) * H)
                x += random.uniform(-.045, .045) * W
                pts.append((x, y))
            br = [pts[random.randint(2, max(2, len(pts) // 2))]]
            for _ in range(random.randint(2, 4)):
                br.append((br[-1][0] + random.choice((-1, 1)) * random.uniform(.02, .05) * W,
                           min(hz, br[-1][1] + random.uniform(.04, .08) * H)))
            self.bolt = (now, pts, br)
        self.bolt_k = 0.0
        if self.bolt:
            a = now - self.bolt[0]
            if a > 0.5:
                self.bolt = None
            else:
                self.bolt_k = 1.0 if a < .07 else .25 if a < .13 else .9 if a < .2 else (.5 - a) / .3 * .6
        f = max(self.bolt_k, self.flash * math.exp(-dt * 5.8))
        return f if f > 0.01 else 0.0

    def _bolt_segs(self, out):
        if self.bolt:
            c = [x * self.bolt_k for x in (.95, .82, .95)]
            for path, w in ((self.bolt[1], 1.5), (self.bolt[2], .8)):
                out += [(*a, *b, w * self.u, *c) for a, b in zip(path, path[1:])]

    def _meteors(self, now, ts, dark, cloud, pk, out):
        if now > self.next_meteor:
            rate, _ = sky.meteor_rate(ts)
            self.next_meteor = now + random.expovariate(max(rate, .1) / 60)
            if dark > .3 and cloud < .85 and len(self.meteors) < 4:
                a = math.radians(random.uniform(25, 65)) * random.choice((-1, 1))
                self.meteors.append((now, random.uniform(.45, .95), random.uniform(.1, .9) * self.W,
                                     random.uniform(.04, .45) * self.hz, math.sin(a), math.cos(a),
                                     random.uniform(.1, .28) * self.W, random.uniform(.6, 1) * dark * (1 - cloud) * pk))
        self.meteors = [m for m in self.meteors if now - m[0] < m[1]]
        for t0, dur, x, y, dx, dy, L, k in self.meteors:
            f = (now - t0) / dur
            fade = min(1, (1 - f) / .3) * min(1, f / .1) * k
            hx, hy, tail = x + dx * L * f, y + dy * L * f, L * .38 * min(1, f * 3)
            for s in range(6):
                a, b, j = tail * s / 6, tail * (s + 1) / 6, fade * (1 - s / 6) ** 2
                out.append((hx - dx * a, hy - dy * a, hx - dx * b, hy - dy * b, self.u * (1.1 - .12 * s), j, .9 * j, .95 * j))

    def _iss(self, ts, loc, cloud, pk, out):
        res = self.space.iss(ts, *loc) if loc else None
        if not res or res[0] < 1.5:
            self.trail, self.iss_told = [], False
            return
        alt, az, lit = res
        x, y = self.sky_xy(alt, az)
        if self.trail and abs(self.trail[-1][0] - x) > self.W / 2:
            self.trail = []
        if not self.trail or abs(self.trail[-1][0] - x) + abs(self.trail[-1][1] - y) > 6 * self.u:
            self.trail = (self.trail + [(x, y)])[-60:]
        vis = lit and self.sun_alt < -4
        if vis and alt > 10 and not self.iss_told and cloud < .7:
            self.iss_told = True
            sky.notify("The ISS is overhead", f"Look {sky.compass(az)}: a bright, steady moving dot.", "starred")
        b, n = (1.0 if vis else .5) * pk, len(self.trail)
        out += [(*p, *q, .6 * self.u, .6 * b * i / n, .16 * b * i / n, .26 * b * i / n)
                for i, (p, q) in enumerate(zip(self.trail, self.trail[1:]))]
        out.append((x, y, x, y, 3 * self.u, b, b * (1 if lit else .3), b * (1 if lit else .35)))
        self.text("iss", "ISS", x + 14 * self.u, y - 18 * self.u, 10, (.6 * b, .28 * b, .33 * b), False)

    def text(self, slot, s, x, y, size, col, centre):
        hit = self.texts.get(slot)
        if not hit or hit[0] != s:
            from PIL import Image, ImageDraw, ImageFont
            px = max(9, int(size * self.u))
            if px not in self.fonts:
                path = subprocess.run(["fc-match", "-f", "%{file}", "Monospace:bold"], capture_output=True, text=True).stdout
                self.fonts[px] = ImageFont.truetype(path.strip(), px)
            f = self.fonts[px]
            w, h = int(f.getlength(s)) + 3, sum(f.getmetrics()) + 2
            img = Image.new("L", (w, h))
            ImageDraw.Draw(img).text((1, 1), s, font=f, fill=255)
            if hit:
                hit[1].release()
            hit = self.texts[slot] = (s, self.ctx.texture((w, h), 1, img.tobytes(), alignment=1), w, h)
        _, tex, w, h = hit
        tex.use(0)
        self.set(self.p_text, box=(round(x - (w / 2 if centre is True else w if centre == 1 else 0)), round(y - h / 2), w, h), col=col, tex=0)
        self.va["text"].render(moderngl.TRIANGLE_STRIP, vertices=4)


def desktop_window(xid):
    from Xlib import Xatom, display
    d = display.Display()
    w = d.create_resource_object("window", xid)
    w.change_property(d.intern_atom("_NET_WM_WINDOW_TYPE"), Xatom.ATOM, 32, [d.intern_atom("_NET_WM_WINDOW_TYPE_DESKTOP")])
    w.set_wm_class("sky-wallpaper", "sky-wallpaper")
    d.flush()
    d.close()


def main():
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    from Xlib import display
    xd = display.Display()
    root = xd.screen().root
    size = lambda: (lambda g: (g.width, g.height))(root.get_geometry())
    W, H = size()
    if not glfw.init():
        raise SystemExit("glfw init failed")
    for k, v in ((glfw.VISIBLE, 0), (glfw.DECORATED, 0), (glfw.FOCUS_ON_SHOW, 0), (glfw.CONTEXT_VERSION_MAJOR, 3),
                 (glfw.CONTEXT_VERSION_MINOR, 3), (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE), (glfw.DEPTH_BITS, 0)):
        glfw.window_hint(k, v)
    win = glfw.create_window(W, H, "Sky wallpaper", None, None)
    if not win:
        raise SystemExit("could not open an OpenGL window")
    desktop_window(glfw.get_x11_window(win))
    glfw.make_context_current(win)
    glfw.swap_interval(0)
    glfw.show_window(win)
    end = time.monotonic() + 1
    while time.monotonic() < end:                    # let the desktop finish sizing the window
        glfw.wait_events_timeout(0.05)
    glfw.set_window_size(win, W, H)
    glfw.set_window_pos(win, 0, 0)
    ctx = moderngl.create_context()
    ctx.screen.viewport = (0, 0, W, H)
    print("GL:", ctx.info["GL_RENDERER"], f"{W}x{H}", flush=True)
    sc = Scene(ctx, W, H)
    sc.loc = location()
    sc.demo_wait = os.environ.get("SKY_DEMO") == "1"
    signal.signal(signal.SIGUSR1, lambda *a: setattr(sc, "demo_wait", sc.demo_t0 is None))
    start = nxt = time.monotonic()
    check, n, q, gpu, cpu0 = start + 2, 0, ctx.query(time=True) if BENCH else None, [], None
    while not glfw.window_should_close(win):
        now = time.monotonic()
        if now > check:
            check = now + 2
            if size() != (W, H):                     # rotated or resized: start again at the new size
                time.sleep(1)
                os.execv(sys.executable, [sys.executable] + sys.argv)
        if q:
            with q:
                sc.draw()
            gpu.append(q.elapsed / 1e6)
            if cpu0 is None and now - start > 4:
                cpu0, n0, tb = time.process_time(), n, now
            if now - start > BENCH + 4:
                g = sorted(gpu[n0:])
                print(f"bench: fps={(n - n0) / (now - tb):.1f} cpu={(time.process_time() - cpu0) / (now - tb) * 100:.1f}% of a core  "
                      f"gpu avg={sum(g) / len(g):.1f}ms p95={g[int(len(g) * .95)]:.1f}ms", flush=True)
                break
        else:
            sc.draw()
        if SHOT and now - start > float(os.environ.get("SKY_SHOT_AT", "9")) and (sc.wx.kind != "storm" or sc.bolt_k > 0.8):
            from PIL import Image
            img = Image.frombytes("RGB", (W, H), ctx.screen.read(viewport=(0, 0, W, H), components=3, alignment=1))
            img.transpose(Image.FLIP_TOP_BOTTOM).save(SHOT)
            break
        glfw.swap_buffers(win)
        glfw.poll_events()
        n += 1
        nxt = max(nxt + 1 / FPS, time.monotonic() - 0.1)
        time.sleep(max(0.0, nxt - time.monotonic()))
    glfw.terminate()


if __name__ == "__main__":
    main()
