class PCM extends AudioWorkletProcessor {
  constructor() { super(); this.block = new Int16Array(512); this.offset = 0; }
  process(inputs) {
    const input = inputs[0]?.[0];
    if (input) for (const value of input) {
      this.block[this.offset++] = Math.round(Math.max(-1, Math.min(1, value)) * (value < 0 ? 32768 : 32767));
      if (this.offset === 512) {
        this.port.postMessage(this.block.buffer, [this.block.buffer]);
        this.block = new Int16Array(512);
        this.offset = 0;
      }
    }
    return true;
  }
}
registerProcessor("pcm-seraph", PCM);

