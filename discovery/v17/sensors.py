"""Build paired training examples from rendered glyphs and eSpeak NG speech."""

import ctypes as c
from pathlib import Path
import numpy as np
from PIL import Image, ImageFont, ImageDraw
import espeakng_loader as loader

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "work/v17"
OUT.mkdir(exist_ok=True, parents=True)
WORDS = "love peace mercy faith wisdom truth justice compassion forgiveness anger fear hope death life light darkness heaven earth water fire prayer charity patience humility freedom duty desire suffering kindness joy courage soul".split()
lib = loader.load_library()
rate = lib.espeak_Initialize(2, 0, str(loader.get_data_path()).encode(), 0)
assert rate > 0
frames = []


@c.CFUNCTYPE(c.c_int, c.POINTER(c.c_short), c.c_int, c.c_void_p)
def audio_callback(wav, n, event):
    if wav and n:
        frames.append(np.ctypeslib.as_array(wav, (n,)).copy())
    return 0


lib.espeak_SetSynthCallback(audio_callback)


def say(word, voice, speed, pitch):
    frames.clear()
    assert lib.espeak_SetVoiceByName(voice.encode()) == 0, voice
    lib.espeak_SetParameter(1, speed, 0)
    lib.espeak_SetParameter(3, pitch, 0)
    s = word.encode()
    assert lib.espeak_Synth(s, len(s) + 1, 0, 1, 0, 1, None, None) == 0
    return np.concatenate(frames)


if __name__ == "__main__" and __import__("sys").argv[-1] == "check":
    for v in [
        "en-us",
        "en",
        "en-sc",
        "en-uk-north",
        "en-uk-rp",
        "en-uk-wmids",
        "en-us+f3",
        "en+f4",
        "en-us+m3",
        "en+f1",
        "en-us+f2",
        "en-us+m2",
        "en+f5",
    ]:
        try:
            print(v, len(say("kindness", v, 160, 50)))
        except AssertionError:
            print("Unavailable", v)
    print(rate)


def picture(img):
    a = np.array(img.convert("L"), dtype=float)
    if np.median(a) > 128:
        a = 255 - a
    mask = a > max(a.max() * 0.45, 32)
    y, x = np.where(mask)
    a = a[y.min() : y.max() + 1, x.min() : x.max() + 1]
    # Use bin centers for a portable JS equivalent.
    i = ((np.arange(16) + 0.5) / 16 * len(a)).astype(int)
    j = ((np.arange(64) + 0.5) / 64 * a.shape[1]).astype(int)
    return np.clip(a[i[:, None], j] / 255, 0, 1).flatten()


def sound(a, sr):
    # Simple time-normalized log power spectrum over 32 frames.
    x = np.interp(np.arange(0, len(a) - 1, sr / 8000), np.arange(len(a)), a)
    x /= max(1e-6, abs(x).max())
    i = np.where(abs(x) > 0.055)[0]
    x = np.pad(x[i.min() : i.max() + 1], 128)
    data = x[
        np.rint(np.linspace(0, len(x) - 256, 32)).astype(int)[:, None] + np.arange(256)
    ]
    power = np.abs(np.fft.rfft(data * np.hanning(256)))[:, :128] ** 2
    z = np.log(0.01 + power.reshape(32, 32, 4).mean(2))
    return ((z - z.mean()) / (z.std() + 1e-6)).flatten()


def make():
    import wave

    rng = np.random.default_rng(1701)
    d = Path("/usr/share/fonts/truetype")
    train = list((d / "dejavu").glob("DejaVuS*.ttf")) + list(
        (d / "liberation2").glob("LiberationS*.ttf")
    )
    test = list((d / "liberation2").glob("LiberationMono*.ttf"))
    if not test:
        train = list((d / "dejavu").glob("DejaVuS*.ttf")) + list(
            (d / "liberation").glob("LiberationS*.ttf")
        )
        test = list((d / "liberation").glob("LiberationMono*.ttf"))
    test += list((d / "artifacts").glob("lato/*Regular.ttf")) + list(
        (d / "artifacts").glob("merriweather/*Regular.ttf")
    )
    assert train and test
    voices = [
        "en-us",
        "en",
        "en-us+f3",
        "en+f4",
        "en-us+m3",
        "en+f1",
        "en-us+f2",
        "en-us+m2",
        "en+f5",
        "en+m4",
    ]
    novel = ["en-us+f4", "en+m1", "en-us+m5", "en+f3"]
    import json

    (OUT / "fonts.json").write_text(
        json.dumps(
            dict(
                train=sorted(map(str, train)),
                test=sorted(map(str, test)),
                voices=voices,
                novel=novel,
            ),
            indent=2,
        )
    )
    for held, count in [(False, 100), (True, 24), (False, 200)]:
        if count == 200:
            rng = np.random.default_rng(1717)
        imgs = []
        sounds = []
        labels = []
        for k, word in enumerate(WORDS):
            for n in range(count):
                font = ImageFont.truetype(
                    str(rng.choice(sorted(test if held else train))),
                    int(rng.integers(32, 62)),
                )
                txt = rng.choice([word.upper(), word.title(), word])
                im = Image.new("L", (880, 160), 255)
                ImageDraw.Draw(im).text((440, 80), txt, font=font, fill=0, anchor="mm")
                im = im.rotate(
                    rng.uniform(-1.5, 1.5),
                    resample=Image.Resampling.BILINEAR,
                    fillcolor=255,
                )
                pic = picture(im)
                imgs.append(np.clip(pic + rng.normal(0, 0.035, pic.shape), 0, 1))
                voice = rng.choice(novel if held else voices)
                speech = say(
                    word, voice, int(rng.integers(126, 209)), int(rng.integers(28, 74))
                )
                raw = speech.astype(float) / 32768
                raw += rng.normal(0, rng.uniform(0, 0.002), len(raw))
                sounds.append(sound(raw, rate))
                labels.append(k)
                if (
                    held
                    and n == 0
                    and word in ["mercy", "wisdom", "peace", "love", "anger"]
                ):
                    im.crop((0, 16, 880, 144)).save(OUT / (word + ".png"))
                    with wave.open(str(OUT / (word + ".wav")), "w") as f:
                        f.setparams((1, 2, rate, 0, "NONE", "uncompressed"))
                        f.writeframes(speech.tobytes())
            print(held, word, flush=True)
        arrays = dict(
            image=np.float32(imgs), sound=np.float32(sounds), y=np.array(labels)
        )
        dest = OUT / ("test.npz" if held else "train.npz")
        if count == 200:
            with np.load(dest) as prior:
                arrays = {k: np.concatenate([prior[k], v]) for k, v in arrays.items()}
        np.savez(dest, **arrays)


if __name__ == "__main__" and __import__("sys").argv[-1] != "check":
    make()
