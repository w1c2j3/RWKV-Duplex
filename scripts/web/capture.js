// Keep the fractional source position across render quanta, including 44.1 kHz input.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.frame = new Float32Array(1280);
    this.index = 0;
    this.phase = 0;
    this.previous = 0;
  }
  process(inputs) {
    const samples = inputs[0][0];
    if (!samples) return true;
    for (const sample of samples) {
      this.phase += 16000;
      while (this.phase >= sampleRate) {
        this.phase -= sampleRate;
        this.frame[this.index++] = sample + (this.previous - sample) * this.phase / 16000;
        if (this.index === 1280) {
          this.port.postMessage(this.frame);
          this.index = 0;
        }
      }
      this.previous = sample;
    }
    return true;
  }
}
registerProcessor('capture', Capture);
