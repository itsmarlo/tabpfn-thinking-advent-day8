"""Render the Day 8 explainer on macOS with the system voice and ffmpeg."""

import re
import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).parent
WORK = ROOT / "results" / "video"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FONT = "/System/Library/Fonts/Avenir Next.ttc"
SLIDES = [
    ("WHEN TO THINK?", "A decision gate for TabPFN-4", ["Six public datasets", "Held-out quality + operational value", "Wall time + API credits"]),
    ("TRUCKS: SAME 372 / 375", "At a fixed 5% inspection budget", ["Log-loss: 1.5% better", "No extra failures caught", "19× time · 9.4× credits"]),
    ("BIKE DEMAND: LEAVE OFF", "Train in 2011 · test in 2012", ["Standard RMSE: 163.6", "Thinking RMSE: 166.7", "Time-aware Thinking: 166.1"]),
    ("THE SPLIT CHANGES THE STORY", "Random rows can flatter Thinking", ["Trucks: +2 random, +0 original", "Homes: 1.6% gain random, loss later", "Test the way deployment works"]),
    ("THE SWITCH RULE", "Spend compute only for useful gains", ["Name the decision and its cost", "Hold out future time or unseen groups", "Compare quality, time, and credits", "Switch on only for repeatable value"]),
]


def narration():
    source = (ROOT / "VIDEO_SCRIPT.md").read_text()
    parts = re.findall(r"## [^\n]+\n\n[“\"](.*?)[”\"]\n\n\*\*Show:", source, re.S)
    if len(parts) != len(SLIDES):
        raise ValueError(f"Expected {len(SLIDES)} narration sections, found {len(parts)}")
    return [" ".join(part.split()) for part in parts]


def font(size, bold=False):
    return ImageFont.truetype(FONT, size, index=1 if bold else 0)


def slide(index, title, subtitle, bullets, path):
    im = Image.new("RGB", (1280, 720), "#0c1729")
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle((56, 42, 1224, 678), radius=28, fill="#14243b")
    draw.text((94, 80), "PRIOR LABS ADVENT  ·  DAY 8", font=font(22), fill="#4ed1bb")
    draw.text((94, 130), title, font=font(52, True), fill="white")
    draw.text((96, 205), subtitle, font=font(28), fill="#b7c8df")
    top = 286
    for bullet in bullets:
        draw.rounded_rectangle((94, top, 1186, top + 67), radius=14, fill="#203a58")
        draw.ellipse((118, top + 25, 136, top + 43), fill="#4ed1bb")
        draw.text((160, top + 12), bullet, font=font(31), fill="white")
        top += 82
    for step in range(len(SLIDES)):
        draw.rounded_rectangle((94 + step * 62, 629, 142 + step * 62, 637), radius=3,
                               fill="#4ed1bb" if step <= index else "#52667e")
    draw.text((765, 616), "github.com/itsmarlo/tabpfn-thinking-advent-day8",
              font=font(16), fill="#b7c8df")
    im.save(path)


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    audio_text = narration()
    clips = []
    for index, ((title, subtitle, bullets), text) in enumerate(zip(SLIDES, audio_text)):
        image_path = WORK / f"slide_{index}.png"
        audio_path = WORK / f"voice_{index}.aiff"
        clip_path = WORK / f"clip_{index}.mp4"
        slide(index, title, subtitle, bullets, image_path)
        subprocess.run(["say", "-v", "Samantha", "-r", "150", "-o", str(audio_path), text], check=True)
        subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-loop", "1", "-framerate", "24",
                        "-i", str(image_path), "-i", str(audio_path), "-shortest", "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        "-b:a", "128k", str(clip_path)], check=True)
        clips.append(clip_path)
        print(f"Rendered scene {index + 1}/{len(SLIDES)}", flush=True)
    concat_path = WORK / "concat.txt"
    concat_path.write_text("".join(f"file '{clip}'\n" for clip in clips))
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", str(concat_path), "-c", "copy", "-movflags", "+faststart", str(ROOT / "explainer.mp4")], check=True)
    print(ROOT / "explainer.mp4")


if __name__ == "__main__":
    main()
