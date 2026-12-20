/* AudioWorklet tap: forwards microphone samples (first channel) to the page's main thread,
 * where voice-dsp.js analyses them. Samples stay inside this browser tab. */
class TapProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch && ch.length) this.port.postMessage(ch.slice(0));
    return true;
  }
}
registerProcessor("prosopo-tap", TapProcessor);
