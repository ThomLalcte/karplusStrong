import numpy as np
import sounddevice as sd
from matplotlib import pyplot as plt
import wave as wav


def export_wav(np_array, samplerate, filename, normalize=True):
    """Save a NumPy array to a WAV file (16-bit PCM).

    Args:
        np_array: 1-D or 2-D numpy array. Float arrays are expected in -1..1 range.
        samplerate: sample rate in Hz (e.g., 44100).
        filename: output path, e.g. 'out.wav'.
        normalize: if True, scale signal to max 0.95 before converting to int16.
    """
    arr = np.asarray(np_array)
    if arr.dtype.kind == 'i':
        # scale integer arrays to float -1..1
        info = np.iinfo(arr.dtype)
        data = arr.astype(np.float32) / max(abs(info.min), info.max)
    else:
        data = arr.astype(np.float32)

    if normalize:
        mx = np.max(np.abs(data))
        if mx > 0:
            data = data / mx * 0.95

    # convert to interleaved int16
    ints = (data * 32767.0).astype(np.int16)
    if ints.ndim == 1:
        nchannels = 1
    else:
        nchannels = ints.shape[1]

    with wav.open(filename, 'wb') as wf:
        wf.setnchannels(nchannels)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(int(samplerate))
        wf.writeframes(ints.tobytes())

fs = 44100
t = np.linspace(0, 5.0, int(fs*5.0), endpoint=False)

stimlenght = int(fs)
stim = np.random.random(int(fs*5.0))-0.5
stim[stimlenght:] = 0

wave = np.zeros(t.size)

delay1 = 880
# delay1 = 440
# delay2 = int(delay1*2**-(3/12))

delayTrack1 = np.zeros(t.size+delay1)
# delayTrack2 = np.zeros(t.size+delay2)

a = 0.3
fliterN = 10

for i in range(t.size):
    wave[i] = (stim[i]+delayTrack1[i])/1.02
    sum = 0
    for ii in range(fliterN):
        sum += delayTrack1[i+delay1-1]
    delayTrack1[i+delay1] = a * wave[i] + (1-a) * sum/(fliterN-0.001)
    # delayTrack2[i+delay2] = (a * wave[i] + (1-a) * delayTrack2[i+delay2-1])

wave = np.clip(wave, -2, 2)

sd.play(wave[stimlenght+441:], fs)

plt.plot(wave)
# plt.show()

# sd.wait()

# Example: export generated buffer to WAV
try:
    export_wav(wave[stimlenght+441:], fs, 'out.wav')
    print('Saved out.wav')
except Exception as e:
    print('Could not save WAV:', e)
