"""Audio-reactive particle orb.   Drag = rotate, ESC = quit."""
import queue
import sys
import time

import numpy as np
import pygame
import sounddevice as sd

# ---------- Configuration ----------
SAMPLE_RATE = 44100
BLOCK_SIZE = 1024
DEVICE_INDEX = 16          # set to None to use the default input
FPS = 60
NOISE_FLOOR = 0.002        # raise if the orb moves while nothing is playing
SENSITIVITY = 1.0          # >1 = stronger reaction
BG = 9

# ---------- Audio ----------
q = queue.Queue(maxsize=8)


def audio_callback(indata, frames, time_, status):
    if status:
        print(status)
    try:
        q.put_nowait(indata.copy())
    except queue.Full:
        pass


def open_stream():
    global SAMPLE_RATE
    error = None
    for dev in dict.fromkeys([DEVICE_INDEX, None]):
        try:
            info = sd.query_devices(dev, "input")
            channels = max(1, min(2, info["max_input_channels"]))
            for rate in (SAMPLE_RATE, int(info["default_samplerate"])):
                try:
                    s = sd.InputStream(device=dev, channels=channels, samplerate=rate,
                                       blocksize=BLOCK_SIZE, callback=audio_callback,
                                       dtype="float32")
                    s.start()
                    SAMPLE_RATE = rate
                    print("Listening on:", info["name"])
                    return s
                except Exception as e:
                    error = e
        except Exception as e:
            error = e
    print("Couldn't start audio stream:", error)
    print(sd.query_devices())
    sys.exit(1)


class Analyzer:
    """Turns audio blocks into bass / mid / high levels (0..1) and beat hits."""
    RANGES = ((30, 160), (160, 2000), (2000, 10000))

    def __init__(self):
        self.ring = np.zeros(2048, np.float32)
        self.window = np.hanning(2048)
        self.peak = np.full(3, 1e-3)
        self.level = np.zeros(3)
        self.avg = np.zeros(3)
        self.last_hit = np.zeros(3)

    def update(self, now, dt):
        while True:
            try:
                block = q.get_nowait()
            except queue.Empty:
                break
            mono = block.mean(axis=1)[-2048:]
            self.ring = np.roll(self.ring, -len(mono))
            self.ring[-len(mono):] = mono
            self.stamp = now

        x = self.ring - self.ring.mean()
        if now - getattr(self, "stamp", 0) > 0.2 or np.sqrt(np.mean(x[-1024:] ** 2)) < NOISE_FLOOR:
            raw = np.zeros(3)
        else:
            mag = np.abs(np.fft.rfft(x * self.window)) / 512
            freqs = np.fft.rfftfreq(2048, 1 / SAMPLE_RATE)
            raw = np.array([np.sqrt(np.sum(mag[(freqs >= lo) & (freqs < hi)] ** 2))
                            for lo, hi in self.RANGES])

        # automatic gain: follow the recent peak of each band
        self.peak = np.maximum(np.maximum(raw, self.peak * 0.5 ** (dt / 4)), 0.01)
        norm = np.clip(raw / self.peak * SENSITIVITY, 0, 1)

        hits = []
        for i in range(3):
            if norm[i] > 0.35 and norm[i] > self.avg[i] * 1.25 + 0.05 and now - self.last_hit[i] > 0.16:
                hits.append((i, float(norm[i])))
                self.last_hit[i] = now
        self.avg += (norm - self.avg) * min(1, dt * 6)

        rate = np.where(norm > self.level, 30, 7)          # fast attack, slow release
        self.level += (norm - self.level) * np.minimum(1, dt * rate)
        return self.level, hits


# ---------- Particles ----------
rng = np.random.default_rng(7)


def unit_vectors(n):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# shell: latitude rings
shell = []
for i in range(1, 110):
    th = np.pi * i / 110
    count = int(round(np.sin(th) * 200))
    ph = 2 * np.pi * np.arange(count) / max(count, 1) + i * 0.02
    shell.append(np.stack([np.sin(th) * np.cos(ph),
                           np.full(count, np.cos(th)),
                           np.sin(th) * np.sin(ph)], 1))
shell = np.concatenate(shell)

inner = unit_vectors(2200)          # thin, evenly spread; the centre stays open
dust = unit_vectors(3000)

direction = np.concatenate([shell, inner, dust]).astype(np.float32)
kind = np.repeat([0, 1, 2], [len(shell), len(inner), len(dust)])
radius = np.concatenate([np.ones(len(shell)),
                         rng.uniform(0.62, 0.93, len(inner)),
                         1.04 + rng.random(len(dust)) ** 2 * 0.36]).astype(np.float32)
N = len(direction)
seed = rng.random(N).astype(np.float32)
jitter = (rng.random((N, 3)) - 0.5).astype(np.float32)


def rotation(ax, ay):
    cx, sx, cy, sy = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    return (rx @ ry).astype(np.float32)


# ---------- Rendering ----------
STOPS = [0.0, 0.2, 0.5, 0.75, 1.0]
COLORS = np.array([[255, 250, 230], [255, 210, 80], [255, 130, 25],
                   [170, 60, 12], [100, 30, 8]], np.float32) / 255


# fixed per-particle values, worked out once so each frame stays cheap
x, y, z = direction.T.copy()
ax, ay, az = x * 3.1, y * 3.7, z * 2.9
is_shell, is_inner, is_dust = kind == 0, kind == 1, kind == 2
base_alpha = np.select([is_inner, is_dust], [0.22 + 0.45 * seed, 0.10 + 0.40 * seed], 0).astype(np.float32)
hit_gain = np.select([is_shell, is_inner], [0.6, 0.3], 0.5).astype(np.float32)
LUT = np.stack([np.interp(np.linspace(0, 1, 256), STOPS, COLORS[:, c]) for c in range(3)],
               1).astype(np.float32) * 255 - BG


def render(img, S, t, R, level, ripples):
    """Draws one frame into img (S x S x 3) and returns the pixels it touched."""
    t = np.float32(t)
    bass, mid, high = (np.float32(v) for v in level)
    n = direction

    # breathing + spectrum wobble
    disp = 0.025 * np.sin(ax + t * 0.9) * np.sin(ay - t * 0.7) * np.sin(az + t * 0.8)
    if mid > 0.02:
        disp += mid * 0.045 * np.sin(x * 7 + t * 5) * np.sin(y * 6 - t * 4)
    if high > 0.02:
        disp += high * 0.02 * np.sin(y * 19 + t * 11) * np.sin(z * 17 - t * 9)

    hit = np.zeros(N, np.float32)
    for origin, start, amp, freq in ripples:
        age = t - np.float32(start)
        d = np.arccos(np.clip(n @ origin, -1, 1)) - age * 2
        near = np.flatnonzero(np.abs(d) < 0.55)     # only the particles on the wave
        d = d[near]
        env = np.exp(-d * d * 18 - age * 1.6) * np.float32(amp)
        disp[near] += np.sin(d * freq) * env * 0.16
        hit[near] += env

    np.minimum(hit, 1, out=hit)                 # stacked ripples stay contained
    np.clip(disp, -0.22, 0.22, out=disp)
    r = radius * (1 + bass * 0.10) + disp
    p = n * r[:, None] + jitter * (hit * 0.07 + is_dust * high * 0.05)[:, None]
    vx, vy, vz = (p @ R.T).T

    scale = S * np.float32(0.33) * 3.6 / (3.6 - vz)
    px = (S / 2 + vx * scale).astype(np.int32)
    py = (S / 2 - vy * scale).astype(np.int32)

    rim = 1 - np.abs(n @ R[2])
    rim = rim * rim * rim
    g = np.clip(vx * 0.5 - vy * 0.12 + 0.5, 0, 1)
    light = 1 - g * 0.6
    alpha = np.where(is_shell, 0.26 + rim * 1.3, base_alpha) * light + hit * hit_gain
    alpha *= 0.85 + 0.15 * np.sin(t * 3 + seed * 40) + high * 0.3
    np.clip(alpha, 0, 1, out=alpha)

    col = (LUT[(g * 255).astype(np.int32)] * alpha[:, None] + BG).clip(0, 255).astype(np.uint8)

    inside = (px >= 0) & (px < S - 1) & (py >= 0) & (py < S - 1)
    big = inside & ((is_shell & (rim * light > 0.35)) | (hit > 0.3) | (seed > 0.93))
    flat = px * S + py
    pixels = img.reshape(-1, 3)
    # dim dots first so bright ones end up on top
    order = np.flatnonzero(inside)
    order = order[np.argsort((alpha[order] * 31).astype(np.uint8), kind="stable")]
    touched = [flat[order]]
    pixels[touched[0]] = col[order]
    big = np.flatnonzero(big)
    for offset in (1, S, S + 1):
        touched.append(flat[big] + offset)
        pixels[touched[-1]] = col[big]
    return np.concatenate(touched)


# ---------- Main ----------
def main():
    stream = open_stream()
    pygame.init()
    info = pygame.display.Info()
    W, H = info.current_w, info.current_h
    screen = pygame.display.set_mode((W, H), pygame.NOFRAME | pygame.SCALED)
    pygame.display.set_caption("Particle Orb Visualizer")
    clock = pygame.time.Clock()
    S = min(W, H, 1080)
    surf = pygame.Surface((S, S))

    frame = np.full((S, S, 3), BG, np.uint8)
    touched = np.empty(0, np.int32)
    analyzer = Analyzer()
    ripples = []
    start = last = time.time()
    R = rotation(0.18, 0)
    dragging = False
    vel_x = vel_y = 0.0                 # leftover drag speed, for a gentle glide
    running = True
    while running:
        turn_x = turn_y = 0.0
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                dragging = True
                vel_x = vel_y = 0.0
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                dragging = False
            elif e.type == pygame.MOUSEMOTION and dragging:
                turn_x += e.rel[1] * 0.006
                turn_y += e.rel[0] * 0.006

        now = time.time()
        t, dt = now - start, min(now - last, 0.1)
        last = now
        level, hits = analyzer.update(now, dt)

        # dragging only turns the orb; ripples come from the audio alone
        if dragging:
            vel_x, vel_y = turn_x, turn_y
        else:
            turn_x, turn_y = vel_x, vel_y + dt * (0.12 + level[1] * 0.35)
            vel_x *= 0.95 ** (dt * 60)
            vel_y *= 0.95 ** (dt * 60)
        u, _, vt = np.linalg.svd(rotation(turn_x, turn_y) @ R)   # svd stops drift
        R = (u @ vt).astype(np.float32)

        for band, strength in hits:
            o = unit_vectors(1)[0].astype(np.float32)
            o[2] = abs(o[2])                      # start on the side facing you
            ripples.append((o @ R, t, strength * (1.0, 0.65, 0.4)[band], (15, 22, 30)[band]))
        ripples = [r for r in ripples if t - r[1] < 2.2][-10:]

        frame.reshape(-1, 3)[touched] = BG        # erase the last frame
        touched = render(frame, S, t, R, level, ripples)
        pygame.surfarray.blit_array(surf, frame)
        screen.fill((BG, BG, BG))
        screen.blit(surf, ((W - S) // 2, (H - S) // 2))
        pygame.display.flip()
        clock.tick_busy_loop(FPS)

    stream.stop()
    stream.close()
    pygame.quit()


if __name__ == "__main__":
    main()
