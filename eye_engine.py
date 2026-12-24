#!/usr/bin/python3
# -*- coding:utf-8 -*-

import time
import math
import os
import random
import sys
import threading
from PIL import Image, ImageDraw

# Path to Waveshare LCD driver
LCD_PROJECT_PATH = "/home/seanakutagawa/LCD_Module_RPI_code/RaspberryPi/python"
if LCD_PROJECT_PATH not in sys.path:
    sys.path.append(LCD_PROJECT_PATH)

from lib import LCD_2inch4


class DroidEye:
    def __init__(self):
        # Init LCD
        self.disp = LCD_2inch4.LCD_2inch4()
        try:
            self.disp.Init()
        except TypeError:
            self.disp.Init(LCD_2inch4.SCAN_DIR_DFT)

        self.disp.clear()

        # Backlight ON
        try:
            if hasattr(self.disp, "bl_DutyCycle"):
                self.disp.bl_DutyCycle(100)
            elif hasattr(self.disp, "BL_DutyCycle"):
                self.disp.BL_DutyCycle(100)
        except Exception as e:
            print("[eye] Could not set backlight:", e)

        self.width = self.disp.width
        self.height = self.disp.height
        self.cx = self.width // 2
        self.cy = self.height // 2
        self.radius = min(self.width, self.height) // 3

        self.running = True
        # Set by AsyncEye when a new state is requested, so long animations
        # (like look_around) stop immediately instead of finishing first.
        self.cancel = threading.Event()
        self._pos = (0.0, 0.0)      # current orb offset, for smooth moves
        self._scale = 1.0
        
    # -------------------------------------------------------------
    # DRAW THE EYE
    # -------------------------------------------------------------
    def _draw_eye(self, x_offset=0, y_offset=0, brightness=255, scale=1.0):
        """Draw a single fuzzy glowing orb that can move around (and shrink to 'focus')."""

        brightness = max(0, min(255, int(brightness)))
        self._pos = (x_offset, y_offset)
        self._scale = scale

        # Base image
        img = Image.new("RGB", (self.width, self.height), (0, 0, 0))
        draw = ImageDraw.Draw(img)

        # Orb position
        max_off = self.radius
        ox = self.cx + max(-max_off, min(max_off, x_offset))
        oy = self.cy + max(-max_off, min(max_off, y_offset))

        # Orb radius
        r = max(4, int(self.radius * scale))

        # We’ll draw a fuzzy glow manually with concentric alpha layers
        layers = 8
        for i in range(layers):
            # The farther out the circle, the dimmer it is
            factor = (layers - i) / layers
            alpha = int(brightness * factor * 0.5)   # outer layers are softer

            rr = int(r * factor)

            # Convert alpha to a gray level since the panel isn't alpha-capable
            gray = alpha

            draw.ellipse(
                (ox - rr, oy - rr, ox + rr, oy + rr),
                fill=(gray, gray, gray)
            )

        self.disp.ShowImage(img)
    # -------------------------------------------------------------
    # STATE HELPERS
    # -------------------------------------------------------------
    def idle(self):
        """Dim, centered glow (waiting for wake word)."""
        self._draw_eye(brightness=90)

    def wake_flash(self):
        """Quick bright flash when wake word is detected."""
        for _ in range(2):
            self._draw_eye(brightness=255)
            time.sleep(0.08)
            self._draw_eye(brightness=130)
            time.sleep(0.08)

    def listening(self):
        """Slightly brighter, attentive glow while listening."""
        self._draw_eye(brightness=200)

    def thinking(self, cycles: int = 6):
        """Short pulse effect while generating a reply."""
        t = 0.0
        for _ in range(cycles):
            b = int(160 + 70 * math.sin(t))
            self._draw_eye(brightness=b)
            t += 0.6
            time.sleep(0.05)

    def speaking(self):
        """Steady, confident glow while TTS is playing."""
        self._draw_eye(brightness=190)

    def standby(self):
        """Dimmer glow when going back to sleep / standby."""
        self._draw_eye(brightness=30)

    def interactive_idle(self):
        """Interactive mode: a smaller, livelier glow than classic idle, so you
        can tell at a glance that Cade is listening to the room."""
        self._draw_eye(brightness=125, scale=0.85)

    def frozen(self):
        """All functions frozen: a tiny dim dot (deaf until 'Hey K4, wake up')."""
        self._draw_eye(brightness=22, scale=0.35)

    def sleeping(self):
        """Asleep: a closed eye, a thin dim line."""
        img = Image.new("RGB", (self.width, self.height), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        w, h = int(self.radius * 0.9), max(2, int(self.radius * 0.06))
        for i, gray in enumerate((10, 20, 32)):
            ww, hh = w - i * 6, h + (2 - i) * 2
            draw.ellipse((self.cx - ww, self.cy + 20 - hh, self.cx + ww, self.cy + 20 + hh),
                         fill=(gray, gray, gray))
        self.disp.ShowImage(img)

    def glance_at(self, nx: float, ny: float, brightness=200, scale=0.9):
        """
        Look toward a spot in the camera image. nx, ny run from -1 (left/top)
        to 1 (right/bottom) as the camera sees it; the caller decides about
        mirroring. Stays there until another eye state is drawn.
        """
        nx = max(-1.0, min(1.0, float(nx)))
        ny = max(-1.0, min(1.0, float(ny)))
        self._glide(nx * self.radius * 0.7, ny * self.radius * 0.45,
                    duration=0.2, brightness=brightness, scale=scale)

    # -------------------------------------------------------------
    # LOOKING AROUND (used while Cade is "seeing" with the camera)
    # -------------------------------------------------------------
    def _glide(self, tx, ty, duration=0.3, brightness=210, scale=1.0, fps=20):
        """Smoothly move the orb to (tx, ty). Returns False if cancelled."""
        sx, sy = self._pos
        s0 = self._scale
        steps = max(1, int(duration * fps))
        for i in range(1, steps + 1):
            if self.cancel.is_set():
                return False
            t = i / steps
            e = t * t * (3 - 2 * t)          # smoothstep easing
            self._draw_eye(
                x_offset=sx + (tx - sx) * e,
                y_offset=sy + (ty - sy) * e,
                brightness=brightness,
                scale=s0 + (scale - s0) * e,
            )
            if self.cancel.wait(1.0 / fps):
                return False
        return True

    def look_around(self, max_seconds: float = 15.0):
        """
        Glance around the room: quick eased moves to random spots, short
        pauses as if studying each one, sometimes 'focusing' (shrinking a
        little). Runs until another eye state is requested, or max_seconds.
        """
        rx = self.radius * 0.7    # how far it may look sideways
        ry = self.radius * 0.45   # and up/down
        end = time.time() + max_seconds
        last = None
        while time.time() < end and not self.cancel.is_set():
            # pick a new spot that isn't right next to the last one
            for _ in range(5):
                tx, ty = random.uniform(-rx, rx), random.uniform(-ry, ry)
                if last is None or abs(tx - last[0]) + abs(ty - last[1]) > self.radius * 0.5:
                    break
            last = (tx, ty)
            focus = random.random() < 0.35
            if not self._glide(tx, ty, duration=random.uniform(0.18, 0.35),
                               brightness=225 if focus else 205,
                               scale=0.85 if focus else 1.0):
                return
            if self.cancel.wait(random.uniform(0.25, 0.7)):
                return
        if not self.cancel.is_set():
            self._glide(0, 0, duration=0.25)

    def snapshot(self, then_look: bool = True):
        """
        'Camera shutter': dart to the center, shrink and flash bright, then
        (by default) carry on looking around while the image is analysed.
        """
        self._glide(0, 0, duration=0.12, brightness=220, scale=0.9)
        for b, sc in ((255, 0.75), (255, 0.7), (180, 0.9), (220, 1.0)):
            self._draw_eye(brightness=b, scale=sc)
            time.sleep(0.04)
        if then_look:
            self.look_around()


    # -------------------------------------------------------------
    # QUICK TEST ANIMATION
    # -------------------------------------------------------------
    def test(self):
        """Simple animation to confirm LCD drawing works."""
        print("[eye-test] Static bright eye")
        self._draw_eye(brightness=220)
        time.sleep(2)

        print("[eye-test] Moving pupil")
        for off in [-40, 0, 40, 0]:
            self._draw_eye(x_offset=off, brightness=220)
            time.sleep(0.4)

        print("[eye-test] Breathing brightness")
        t = 0
        for _ in range(40):
            b = int(150 + 80 * math.sin(t))
            self._draw_eye(brightness=b)
            t += 0.2
            time.sleep(0.05)

    # -------------------------------------------------------------
    def shutdown(self):
        """Fade the eye out."""
        for r in range(self.radius, 0, -4):
            img = Image.new("RGB", (self.width, self.height), "black")
            draw = ImageDraw.Draw(img)
            draw.ellipse(
                (self.cx - r, self.cy - r,
                 self.cx + r, self.cy + r),
                fill="white"
            )
            self.disp.ShowImage(img)
            time.sleep(0.02)

        self.disp.clear()


# -------------------------------------------------------------
# MAIN (TEST MODE)
# -------------------------------------------------------------
if __name__ == "__main__":
    eye = DroidEye()
    try:
        eye.test()
    except KeyboardInterrupt:
        pass
    finally:
        eye.shutdown()
