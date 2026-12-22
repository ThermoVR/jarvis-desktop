# sky-wallpaper

The living sky from [jarvis-desktop](https://github.com/ThermoVR/jarvis-desktop/tree/main) as a standalone
animated wallpaper: no face, no voice, no Claude. Rewritten so the GPU does nearly all the drawing.
Mostly AI-assisted code, not maintained, but feel free to steal ideas from it.

![Winter evening, strong summer sun, smog, solar wind and aurora glow, sunrise, freezing rain](docs/sky.png)

## What's live

Everything is shown in the scene itself, without numbers:

- **Clouds:** low, middle and high cloud cover, from clear to fully overcast, drifting with the wind
- **Weather:** rain, snow, fog and thunderstorms; icy glints on the grid in freezing rain
- **Snow on the ground:** drifts on the grid, from the real snow depth
- **Sun:** real position, warm light at sunrise and sunset, rays that grow with the UV index, and soft markers
  on the horizon where it rises (orange) and sets (purple) today
- **Night:** real moon and moon phase, stars, meteor showers, ISS passes
- **Northern lights:** curtains from the live NOAA Kp index, and a green glow on the horizon beforehand when the
  24 h forecast makes them possible
- **Solar wind:** fine streaks flowing away from the sun, faster when it is stronger
- **Air quality:** brown haze along the horizon when it is poor
- **Vital signs:** the grid speeds up with CPU load, the horizon glows orange when the CPU runs hot

**Time-lapse:** play the next 24 hours of the forecast in 72 seconds:

```sh
systemctl --user kill --kill-whom=main -s USR1 sky-wallpaper
```

**Optional forecast panel:** clock, temperature, weather alerts (Canada), 24 h graph, 5 days and details. Remove
`SKY_HUD=0` from the service file to show it. The portrait layout is untested.

Your location stays in a local file. It is sent, rounded to two decimals, to Open-Meteo for the weather and to
Environment Canada for alerts.

## Speed

1920x1080 at 30 fps on an i7-6500U laptop with a GeForce 940MX, without the panel:

| Scene | GPU time per frame | CPU (one core) |
|---|---|---|
| Clear night | 2.5 ms | 7 % |
| Heavy rain or snow | 3.7 ms | 10 % |
| Overcast | 4.0 ms | 7 % |
| Thunderstorm | 4.1 ms | 9 % |
| Northern lights and solar wind | 5.2 ms | 7 % |
| Everything at once | 6.3 ms | 9 % |

The desktop itself used another 9-16 % of a core to show the frames. Clouds are drawn at half resolution every
second frame (`SKY_CLOUD_DIV`, `SKY_CLOUD_EVERY`), which kept this laptop's fan off in short tests.
The older renderer on `main` used about 62 % of a core for a storm with northern lights, without clouds.

## Install

Tested on Zorin OS 18 (Ubuntu 24.04 base), GNOME on Wayland. It draws through XWayland as a desktop-type
window, so other desktops may or may not place it behind your windows. OpenGL 3.3 is required.

```sh
sudo apt install python3-numpy python3-pil python3-xlib python3-moderngl python3-pyglfw python3-sgp4 libglfw3
git clone -b sky-wallpaper https://github.com/ThermoVR/jarvis-desktop ~/.local/share/sky-wallpaper
cd ~/.local/share/sky-wallpaper
mkdir -p ~/.config/sky-wallpaper ~/.config/systemd/user
cp location.conf.example ~/.config/sky-wallpaper/location.conf     # then put your coordinates in it
cp sky-wallpaper.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now sky-wallpaper
```

Turn it off with `systemctl --user disable --now sky-wallpaper`.

## Try the effects

```sh
SKY_CLOUDS=60,20,0 FACE_WEATHER=storm FACE_AURORA=7 FACE_SKY_TIME=2026-12-22T22:30 python3 sky_gpu.py
```

All the settings and test switches are listed at the top of `sky_gpu.py` and `sky.py`.

## Data

[Open-Meteo](https://open-meteo.com/) (weather and air quality, CC BY 4.0), Environment and Climate Change Canada
(alerts), NOAA SWPC (space weather) and CelesTrak (ISS orbit). No keys needed.

## License

MIT
