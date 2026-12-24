"""Screens full of smooth fades (glossy logos, shaded toolbars, text and icons
over gradients, soft shadows), drawn by headless Chrome from the HTML below: the
weak spot of the screenshot coder. Writes testimgs/fades/*.png (640 x 400).
TUNE pictures are for choosing settings; HELD pictures only for checking them.
The pixels depend on the Chrome version and the system fonts, so the PNGs are
kept in the repository. usage: python tools/make_fades.py [path to Chrome]"""
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "testimgs" / "fades"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
W, H = 640, 400
CSS = "*{box-sizing:border-box;margin:0}body{width:640px;height:400px;overflow:hidden;font:14px Helvetica,Arial,sans-serif;color:#fff}"

ICONS = ("<svg width=22 height=22 viewBox='0 0 24 24' fill=none stroke=currentColor stroke-width=2>{}</svg>")
SHAPES = ["<circle cx=12 cy=12 r=8 /><path d='M12 8v4l3 2'/>", "<path d='M4 12l6 6L20 6'/>", "<path d='M5 5l14 14M19 5L5 19'/>",
          "<rect x=4 y=4 width=16 height=16 rx=3 /><path d='M8 12h8M12 8v8'/>", "<path d='M12 3l9 17H3z'/>",
          "<path d='M4 18V9l8-5 8 5v9z'/>"]


def icons(style=""):
    return "".join(f"<span style='display:inline-block;margin:0 9px;{style}'>{ICONS.format(s)}</span>" for s in SHAPES)


TUNE = {
    "logo": """<body style='background:#f4f6f9;display:flex;align-items:center;justify-content:space-around'>
<div style='width:230px;height:230px;border-radius:50px;background:linear-gradient(160deg,#5ec8ff,#0a5bd3 60%,#06357e);position:relative;box-shadow:0 14px 30px rgba(0,30,90,.35)'>
<div style='position:absolute;left:12px;right:12px;top:8px;height:95px;border-radius:44px 44px 90px 90px;background:linear-gradient(rgba(255,255,255,.75),rgba(255,255,255,.05))'></div>
<div style='position:absolute;inset:0;font:bold 130px Georgia;text-align:center;line-height:230px;text-shadow:0 4px 8px rgba(0,0,0,.4)'>V</div></div>
<div style='width:210px;height:210px;border-radius:50%;background:radial-gradient(circle at 35% 28%,#fff,#ffb14d 22%,#e0480a 65%,#6d1a00)'></div></body>""",
    "toolbar": f"""<body style='background:linear-gradient(#2b2f36,#191b1f)'>
<div style='height:54px;background:linear-gradient(#4a505a,#2d3138);border-bottom:1px solid #111;padding:15px 10px;color:#cfd6e0'>{icons()}<b style='margin-left:20px'>Untitled project - Editor</b></div>
<div style='height:40px;background:linear-gradient(90deg,#3a3f48,#23262b);padding:11px 20px;color:#9fb0c5'>File &nbsp; Edit &nbsp; Selection &nbsp; View &nbsp; Go &nbsp; Run &nbsp; Terminal &nbsp; Help</div>
<div style='padding:22px;line-height:24px;color:#aeb8c6'>Layers<br>Adjustments and masks<br>History of the last twenty changes<br>Colour balance 0.35 / 0.50 / 0.15<br>
<div style='margin-top:18px;height:90px;border-radius:8px;background:linear-gradient(90deg,#1d4e89,#7b2d8b,#c0392b);padding:34px 20px;color:#fff'>Gradient map preview 0% to 100%</div></div></body>""",
    "hero": """<body style='background:linear-gradient(125deg,#1a2a6c,#b21f1f 55%,#fdbb2d);padding:60px 46px'>
<h1 style='font-size:40px;line-height:46px'>Every picture is made of smaller pictures</h1>
<p style='margin-top:20px;font-size:17px;line-height:27px;width:470px;opacity:.9'>Store the shapes, not the pixels. Text, icons and soft light in one small file that opens at any size.</p>
<div style='margin-top:30px;display:inline-block;padding:14px 30px;border-radius:26px;background:rgba(255,255,255,.18);border:1px solid rgba(255,255,255,.5)'>Get started</div></body>""",
    "cards": "<body style='background:linear-gradient(#eef2f7,#d5dce8);color:#27313f;padding:26px'>" + "".join(
        f"""<div style='float:left;width:180px;height:155px;margin:8px;padding:18px;border-radius:14px;background:linear-gradient(#fff,#f1f4f9);box-shadow:0 8px 22px rgba(30,50,90,.22)'>
<div style='width:36px;height:36px;border-radius:50%;background:linear-gradient(135deg,{c},#fff);margin-bottom:12px'></div><b>{t}</b><br><span style='color:#66758a;line-height:22px'>{v} this week</span></div>"""
        for c, t, v in (("#2d7ff9", "Visitors", "12,480"), ("#20c997", "Orders", "1,036"), ("#ff6b6b", "Returns", "42"),
                        ("#845ef7", "Messages", "318"), ("#fcc419", "Reviews", "97"), ("#339af0", "Downloads", "5,210"))) + "</body>",
}
HELD = {
    "player": f"""<body style='background:radial-gradient(circle at 30% 20%,#5b2a86,#1b1033 70%);padding:40px'>
<div style='width:190px;height:190px;float:left;border-radius:12px;background:conic-gradient(from 40deg,#ff7a18,#af002d,#319197,#ff7a18);box-shadow:0 18px 40px rgba(0,0,0,.5)'></div>
<div style='margin-left:225px;padding-top:26px'><h2>Slow Light</h2><p style='opacity:.7;margin:8px 0 26px'>The Long Exposure - Side B</p>{icons('opacity:.85')}</div>
<div style='clear:both;padding-top:46px'><div style='height:6px;border-radius:3px;background:linear-gradient(90deg,#ff7a18 0,#ff3d77 42%,rgba(255,255,255,.2) 42%)'></div>
<p style='margin-top:10px;opacity:.6'>1:42<span style='float:right'>4:05</span></p></div></body>""",
    "weather": """<body style='background:linear-gradient(#2f80c9,#8ec5ee 70%,#f3e3c3);padding:30px 40px'>
<div style='font-size:22px'>Saturday afternoon</div><div style='font-size:92px;font-weight:200'>21&deg;</div><div style='opacity:.9'>Mostly clear, wind 12 km/h from the west</div>
<div style='margin-top:34px;display:flex;justify-content:space-between;background:rgba(255,255,255,.2);border-radius:16px;padding:16px 24px;text-align:center;line-height:26px'>"""
    + "".join(f"<div>{d}<br><b>{t}&deg;</b><br><span style='opacity:.75'>{r}%</span></div>" for d, t, r in
              (("Sun", 22, 5), ("Mon", 19, 40), ("Tue", 17, 65), ("Wed", 18, 30), ("Thu", 21, 10), ("Fri", 23, 0))) + "</div></body>",
    "buttons": "<body style='background:linear-gradient(90deg,#fdfdfd,#cfd4da);padding:34px 30px'>" + "".join(
        f"<div style='float:left;margin:12px;width:168px;height:56px;border-radius:{r}px;background:linear-gradient({a},{b} 50%,{c} 51%,{a});border:1px solid {c};box-shadow:0 3px 6px rgba(0,0,0,.3),inset 0 1px 0 rgba(255,255,255,.6);text-align:center;line-height:54px;font-weight:bold;font-size:16px;text-shadow:0 -1px 1px rgba(0,0,0,.4)'>{t}</div>"
        for a, b, c, r, t in (("#7db9e8", "#2989d8", "#1e5799", 8, "Download"), ("#b4e391", "#61c419", "#3f8f0e", 28, "Accept all"),
                              ("#f3a6a0", "#e0382b", "#9e1a10", 8, "Delete"), ("#ffd97a", "#f5a90a", "#b87700", 28, "Preview"),
                              ("#c9c9c9", "#8a8a8a", "#5b5b5b", 8, "Cancel"), ("#d5b3ff", "#8b3ff0", "#5714a8", 28, "Subscribe"),
                              ("#8fe3dc", "#17a79b", "#0b6b63", 8, "Continue"), ("#f7b2d9", "#e0408f", "#961c5c", 28, "Share link"),
                              ("#9fb4c9", "#4a6782", "#2a3f54", 8, "Settings"))) + "</body>",
    "dialog": """<body style='background:linear-gradient(200deg,#0f2027,#203a43,#2c5364);padding:56px 95px'>
<div style='height:280px;border-radius:12px;background:linear-gradient(#fafbfc,#dfe4ea);color:#2a3440;box-shadow:0 24px 60px rgba(0,0,0,.6);overflow:hidden'>
<div style='height:42px;background:linear-gradient(#e9edf2,#c3cbd5);border-bottom:1px solid #a9b3bf;padding:13px 18px;font-weight:bold'>Export settings</div>
<div style='padding:22px;line-height:32px'>Format: portable shapes, version 5<br>Quality: visually lossless (52 dB)<br>Destination: Documents / exports / autumn
<div style='margin-top:20px;height:16px;border-radius:8px;background:linear-gradient(#b7c0cb,#d9dfe6)'><div style='width:64%;height:16px;border-radius:8px;background:linear-gradient(#8fd3ff,#1b7fd6)'></div></div>
<span style='color:#66727f'>64% complete, about 12 seconds left</span></div></div></body>""",
}


def draw(chrome, name, body):
    with tempfile.TemporaryDirectory() as t:
        page = Path(t) / "p.html"
        page.write_text(f"<!doctype html><meta charset=utf-8><style>{CSS}</style>{body}", encoding="utf-8")
        subprocess.run([chrome, "--headless=new", f"--user-data-dir={t}/profile", "--no-first-run", "--hide-scrollbars",
                        "--force-device-scale-factor=1", f"--window-size={W},{H}", f"--screenshot={OUT / (name + '.png')}",
                        page.as_uri()], check=True, capture_output=True, timeout=120)
    return name


def main():
    chrome = sys.argv[1] if len(sys.argv) > 1 else CHROME
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as ex:   # each Chrome takes a few hundred MB
        for name in ex.map(lambda kv: draw(chrome, *kv), {**TUNE, **HELD}.items()):
            print(name, (OUT / f"{name}.png").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
