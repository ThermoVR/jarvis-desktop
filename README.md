# sky-wallpaper

The living sky from [jarvis-desktop](https://github.com/ThermoVR/jarvis-desktop/tree/main) as a standalone
animated wallpaper: no face, no voice, no Claude. Rewritten so the GPU does nearly all the drawing.
Mostly AI-assisted code, not maintained, but feel free to steal ideas from it.

![Broken cloud, northern lights, snow and a thunderstorm](docs/sky.png)

## What's live

- **Clouds:** low, middle and high cloud cover, from clear to fully overcast, drifting with the wind
- **Weather:** rain, snow, fog and thunderstorms ([Open-Meteo](https://open-meteo.com/), no key needed)
- **Sky:** real sun, moon and moon phase, stars, meteor showers, ISS passes (CelesTrak)
- **Northern lights:** from the NOAA Kp index, with a notification when they may be visible
- **Vital signs:** the grid speeds up with CPU load, the horizon glows orange when the CPU runs hot

Your location stays in a local file. It is sent to Open-Meteo, rounded to two decimals, to get the weather.

## Speed

1920x1080 at 30 fps on an i7-6500U laptop:

| | CPU (one core) | GPU time per frame |
|---|---|---|
| GeForce 940MX, light cloud | 8 % | 5.5 ms |
| GeForce 940MX, storm + aurora + clouds | 10 % | 13.4 ms |
| Intel HD 520, light cloud | 5 % | 11.7 ms |
| Intel HD 520, storm + aurora + clouds | 5 % | 23.4 ms |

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

## License

MIT
