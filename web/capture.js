// Resample mono browser audio (8 kHz .. 96 kHz) to 16 kHz via fractional-phase linear interpolation
// and transfer each 80 ms (1280-sample) PCM16 frame with zero-copy ArrayBuffer transfer.
const TARGET_RATE = 16000;
const FRAME_SAMPLES = 1280;

class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.samples = new Int16Array(FRAME_SAMPLES);
    this.index = 0;
    this.phase = 0;
    this.prev = 0;
    this.hasPrev = false;
  }

  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!channel || channel.length === 0) return true;

    for (let i = 0; i < channel.length; i++) {
      const curr = channel[i];
      if (!this.hasPrev) {
        this.prev = curr;
        this.hasPrev = true;
        continue;
      }

      while (this.phase < TARGET_RATE) {
        const frac = this.phase / TARGET_RATE;
        const val = this.prev + frac * (curr - this.prev);
        const clamped = val <= -1 ? -1 : (val >= 1 ? 1 : val);
        this.samples[this.index++] = Math.max(-32768, Math.min(32767, Math.round(clamped * 32767)));
        if (this.index === FRAME_SAMPLES) {
          const copy = this.samples;
          this.samples = new Int16Array(FRAME_SAMPLES);
          this.index = 0;
          this.port.postMessage(copy, [copy.buffer]);
        }
        this.phase += sampleRate;
      }

      this.phase -= TARGET_RATE;
      this.prev = curr;
    }
    return true;
  }
}

registerProcessor("capture", Capture);
