#!/usr/bin/env python3
"""Record new takes of the alarm, build a template from them and test it.

Run INSIDE the ros_bridge container on the Jetson (it needs the microphone), with
alarm_node stopped (it holds the mic):

    cd /ros_ws/ENEE408I/src/final/final
    python3 record_alarm.py                       # record 5 takes
    python3 record_alarm.py --build               # ... then build + test a template
    python3 record_alarm.py --build --install     # ... and make it the one alarm_node uses
    python3 record_alarm.py --build-only ../alarm_takes_usb-composite_20261130-1400

For each take: press Enter, stay quiet ~2 s, start the alarm, let it run for most of
the take, stop it ~2 s before the end. The quiet parts at both ends are needed (they
give build_template.py its noise floor). Record in the room / at the distance where
the robot will hear it. Takes are 16-bit mono WAV at 48 kHz, like the original
alarm_takes/, saved as <out>/alarm_NN_raw.wav.

--build runs build_template.py on all takes, then a leave-one-out check: each take is
replayed through a template built from the OTHER takes, which is a fair test of
whether the detector generalises (build_template.py's own self-test replays the
training takes, which is optimistic).

--install copies the template to ../alarm_template.npz (the old one is kept as
alarm_template.npz.bak-<time>). Then rebuild so the launch file picks it up:
    cd /ros_ws/ENEE408I && colcon build --packages-select final
"""
import argparse
import glob
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)                   # src/final
sys.path.insert(0, HERE)
from alarm_dsp import Detector, load_template, read_wav  # noqa: E402

RATE = 48000


# ----------------------------------------------------------------------------- mic
def pick_mic(sd, names):
    """First input device matching one of `names` (priority order) that opens at RATE."""
    inputs = [(i, d['name']) for i, d in enumerate(sd.query_devices()) if d['max_input_channels'] > 0]
    for rank, n in enumerate(names):
        dev = next((i for i, dn in inputs if n.lower() in dn.lower()), None)
        if dev is None:
            print('Microphone %r not available (unplugged, or in use: is alarm_node running?)' % n)
            continue
        try:
            sd.check_input_settings(device=dev, samplerate=RATE, channels=1, dtype='int16')
        except Exception as e:
            print('Microphone %r cannot record at %d Hz: %s' % (n, RATE, e))
            continue
        name = sd.query_devices(dev)['name']
        print('Microphone: %s%s' % (name, '' if rank == 0 else '  (FALLBACK)'))
        return dev, name
    sys.exit('No usable microphone among %s. Inputs: %s' % (names, [dn for _, dn in inputs]))


def slug(name):
    return re.sub(r'[^a-z0-9]+', '-', name.lower().split(':')[0]).strip('-') or 'mic'


# ----------------------------------------------------------------------------- record
def dbfs(x):
    rms = np.sqrt(np.mean(np.square(x.astype(np.float64)))) if len(x) else 0.0
    return 20 * np.log10(max(rms, 1e-9) / 32768.0)


def record_take(sd, dev, seconds):
    q = queue.Queue()
    stream = sd.InputStream(samplerate=RATE, channels=1, dtype='int16', device=dev, blocksize=2048,
                            callback=lambda data, frames, t, status: q.put(data[:, 0].copy()))
    chunks, n_total = [], int(seconds * RATE)
    t0 = time.monotonic()
    with stream:
        while sum(len(c) for c in chunks) < n_total:
            c = q.get()
            chunks.append(c)
            level = dbfs(c)
            bar = '#' * int(max(0.0, min(40.0, (level + 70) * 40 / 70)))
            print('\r  %4.1f/%.0fs  %6.1f dBFS |%-40s|%s' % (
                time.monotonic() - t0, seconds, level, bar,
                ' CLIP' if np.abs(c).max() >= 32767 else '     '), end='', flush=True)
    print()
    return np.concatenate(chunks)[:n_total]


def assess(x):
    """Quick quality check; returns a list of warnings (empty = looks fine)."""
    warn = []
    sec = [dbfs(x[i:i + RATE // 4]) for i in range(0, len(x) - RATE // 4 + 1, RATE // 4)]  # 0.25 s blocks
    loud, quiet = max(sec), min(sec)
    clip = np.mean(np.abs(x) >= 32767) * 100
    head, tail = sec[:6], sec[-6:]   # first / last 1.5 s
    print('  peak level %.1f dBFS, quietest %.1f dBFS -> %.0f dB above the background; clipped %.2f%%'
          % (loud, quiet, loud - quiet, clip))
    if clip > 0.1:
        warn.append('clipping: move the mic further from the alarm')
    if loud - quiet < 15:
        warn.append('alarm only %.0f dB above the background: too far / too quiet' % (loud - quiet))
    if min(head) > quiet + 10 or min(tail) > quiet + 10:
        warn.append('no quiet at the start or end: start the alarm ~2 s in, stop it ~2 s before the end')
    return warn


def save_wav(path, x):
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(x.astype('<i2').tobytes())


# ----------------------------------------------------------------------------- build + test
def build(takes, out, extra=()):
    cmd = [sys.executable, os.path.join(HERE, 'build_template.py')] + list(takes) + ['-o', out] + list(extra)
    return subprocess.run(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def detected(template_path, wav_path):
    x, _ = read_wav(wav_path)
    det = Detector(load_template(template_path))
    events = []
    for i in range(0, len(x), 1024):
        events += [(ev, det.time_s) for ev in det.feed(x[i:i + 1024])]
    return events


def build_and_test(takes, out):
    print('\n== Building template from %d takes -> %s' % (len(takes), out))
    r = build(takes, out)
    print(r.stdout)
    if r.returncode != 0:
        sys.exit('build_template.py failed')
    if len(takes) < 3:
        print('(need >= 3 takes for the leave-one-out check)')
        return True
    print('== Leave-one-out check (each take vs a template built from the others):')
    passed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, held_out in enumerate(takes):
            tpl = os.path.join(tmp, 'loo_%d.npz' % i)
            if build(takes[:i] + takes[i + 1:], tpl).returncode != 0:
                print('  %s: could not build a template without it' % os.path.basename(held_out))
                continue
            events = detected(tpl, held_out)
            ok = bool(events)
            passed += ok
            print('  %s: %s' % (os.path.basename(held_out),
                                ', '.join('%s @ %.1fs' % e for e in events) if ok else 'NOT DETECTED'))
    print('  %d/%d held-out takes detected' % (passed, len(takes)))
    if passed < len(takes):
        print('  -> record more / cleaner takes (alarm clearly louder than the room, no clipping)')
    return passed == len(takes)


def install(template):
    dst = os.path.join(PKG, 'alarm_template.npz')
    if os.path.exists(dst):
        bak = dst + '.bak-' + time.strftime('%Y%m%d-%H%M%S')
        shutil.copy2(dst, bak)
        print('Old template kept as %s' % bak)
    shutil.copy2(template, dst)
    print('Installed %s\nNow rebuild so the launch file uses it:\n'
          '  cd /ros_ws/ENEE408I && colcon build --packages-select final' % dst)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-n', '--takes', type=int, default=5, help='takes to record (default 5)')
    ap.add_argument('-s', '--seconds', type=float, default=15.0, help='length of each take (default 15)')
    ap.add_argument('--mic', default='USB Composite,C270', help='mic names in priority order')
    ap.add_argument('-o', '--out', default='', help='folder for the takes (default ../alarm_takes_<mic>_<time>)')
    ap.add_argument('--build', action='store_true', help='build + test a template after recording')
    ap.add_argument('--build-only', metavar='DIR', help='skip recording; build + test from DIR/*_raw.wav')
    ap.add_argument('--template', default='', help='template output (default <takes folder>/alarm_template.npz)')
    ap.add_argument('--install', action='store_true', help='make the new template the one alarm_node uses')
    a = ap.parse_args()

    if a.build_only:
        takes = sorted(glob.glob(os.path.join(a.build_only, '*_raw.wav')))
        if not takes:
            sys.exit('No *_raw.wav files in %s' % a.build_only)
        out_dir = a.build_only
    else:
        import sounddevice as sd
        dev, mic = pick_mic(sd, [m.strip() for m in a.mic.split(',') if m.strip()])
        out_dir = a.out or os.path.join(PKG, 'alarm_takes_%s_%s' % (slug(mic), time.strftime('%Y%m%d-%H%M')))
        os.makedirs(out_dir, exist_ok=True)
        print('Saving takes to %s\n' % out_dir)
        print('Each take is %.0f s: stay quiet ~2 s, start the alarm, stop it ~2 s before the end.'
              % a.seconds)
        takes = []
        k = 1
        while k <= a.takes:
            path = os.path.join(out_dir, 'alarm_%02d_raw.wav' % k)
            if input('\nTake %d/%d: press Enter to start (q = stop recording) ' % (k, a.takes)).strip().lower() == 'q':
                break
            x = record_take(sd, dev, a.seconds)
            warnings = assess(x)
            for w in warnings:
                print('  WARNING: ' + w)
            choice = input('  [Enter] keep, [r] redo, [q] keep and stop: ' if not warnings else
                           '  [r] redo (recommended), [Enter] keep anyway, [q] keep and stop: ').strip().lower()
            if choice == 'r':
                continue
            save_wav(path, x)
            takes.append(path)
            print('  saved %s' % path)
            k += 1
            if choice == 'q':
                break
        if not takes:
            sys.exit('No takes recorded.')
        print('\n%d take(s) in %s' % (len(takes), out_dir))

    if a.build or a.build_only or a.install:
        template = a.template or os.path.join(out_dir, 'alarm_template.npz')
        ok = build_and_test(takes, template)
        if a.install:
            if ok or input('Not every held-out take was detected. Install anyway? [y/N] ').strip().lower() == 'y':
                install(template)
            else:
                print('Not installed; the current template is unchanged.')
    else:
        print('Build a template from them with:\n  python3 record_alarm.py --build-only %s' % out_dir)


if __name__ == '__main__':
    main()
