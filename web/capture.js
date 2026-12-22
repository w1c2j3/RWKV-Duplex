// Downsample the browser's mono input to 16 kHz and send one 80 ms frame.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.samples = new Int16Array(1280);
    this.phase = this.sum = this.count = this.index = 0;
  }
  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!channel) return true;
    for (const value of channel) {
      this.sum += value;
      this.count++;
      this.phase += 16000;
      if (this.phase < sampleRate) continue;
      this.phase -= sampleRate;
      this.samples[this.index++] = Math.max(-1, Math.min(1, this.sum / this.count)) * 32767;
      this.sum = this.count = 0;
      if (this.index === this.samples.length) {
        this.port.postMessage(new Int16Array(this.samples));
        this.index = 0;
      }
    }
    return true;
  }
}
registerProcessor("capture", Capture);
