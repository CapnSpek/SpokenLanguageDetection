/**
 * Microphone capture module:
 * - Requests microphone permission via getUserMedia
 * - Exposes an AnalyserNode for 60 fps canvas visualization
 * - Downsamples live mic audio to 16 kHz mono float32 PCM chunks (~250 ms each)
 */

const WORKLET_SOURCE = `
class PcmCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input[0] && input[0].length > 0) {
      this.port.postMessage(input[0].slice());
    }
    return true;
  }
}
registerProcessor("pcm-capture-processor", PcmCaptureProcessor);
`;

function downsampleLinear(samples, inRate, outRate) {
  if (inRate === outRate) {
    return samples instanceof Float32Array ? samples : new Float32Array(samples);
  }
  const ratio = inRate / outRate;
  const outLength = Math.max(1, Math.floor(samples.length / ratio));
  const out = new Float32Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = samples[idx] ?? 0;
    const s1 = samples[Math.min(idx + 1, samples.length - 1)] ?? s0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

export class AudioCapture {
  constructor({ targetRate = 16000, chunkMs = 250, onPcmChunk } = {}) {
    this.targetRate = targetRate;
    this.chunkSamples = Math.round((targetRate * chunkMs) / 1000);
    this.onPcmChunk = onPcmChunk || (() => {});

    this.stream = null;
    this.context = null;
    this.analyser = null;
    this.source = null;
    this.processor = null;
    this._pending = [];
    this._pendingCount = 0;
    this._workletUrl = null;
  }

  async start() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Microphone API unavailable (requires localhost or HTTPS).");
    }

    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
      video: false,
    });

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    this.context = new AudioCtx();
    if (this.context.state === "suspended") {
      await this.context.resume();
    }

    this.source = this.context.createMediaStreamSource(this.stream);
    this.analyser = this.context.createAnalyser();
    this.analyser.fftSize = 2048;
    this.analyser.smoothingTimeConstant = 0.82;
    this.source.connect(this.analyser);

    // Prefer modern AudioWorklet; fall back cleanly to ScriptProcessorNode if needed
    if (this.context.audioWorklet) {
      const blob = new Blob([WORKLET_SOURCE], { type: "application/javascript" });
      this._workletUrl = URL.createObjectURL(blob);
      await this.context.audioWorklet.addModule(this._workletUrl);
      this.processor = new AudioWorkletNode(this.context, "pcm-capture-processor");
      this.processor.port.onmessage = (event) => this._handleRawFrame(event.data);
      this.source.connect(this.processor);
      // Connect to a silent gain node so Chrome keeps the worklet ticking without echoing mic audio
      const mute = this.context.createGain();
      mute.gain.value = 0;
      this.processor.connect(mute);
      mute.connect(this.context.destination);
    } else {
      this.processor = this.context.createScriptProcessor(4096, 1, 1);
      this.processor.onaudioprocess = (event) => {
        const input = event.inputBuffer.getChannelData(0);
        this._handleRawFrame(new Float32Array(input));
      };
      this.source.connect(this.processor);
      const mute = this.context.createGain();
      mute.gain.value = 0;
      this.processor.connect(mute);
      mute.connect(this.context.destination);
    }

    return this.analyser;
  }

  _handleRawFrame(frame) {
    if (!this.context) return;
    const downsampled = downsampleLinear(frame, this.context.sampleRate, this.targetRate);
    this._pending.push(downsampled);
    this._pendingCount += downsampled.length;

    if (this._pendingCount >= this.chunkSamples) {
      const merged = new Float32Array(this._pendingCount);
      let offset = 0;
      for (const part of this._pending) {
        merged.set(part, offset);
        offset += part.length;
      }
      this._pending = [];
      this._pendingCount = 0;
      this.onPcmChunk(merged);
    }
  }

  async stop() {
    this._pending = [];
    this._pendingCount = 0;

    if (this.processor) {
      try {
        this.processor.disconnect();
      } catch (_) {}
      this.processor = null;
    }
    if (this.source) {
      try {
        this.source.disconnect();
      } catch (_) {}
      this.source = null;
    }
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
    if (this.context) {
      try {
        await this.context.close();
      } catch (_) {}
      this.context = null;
    }
    if (this._workletUrl) {
      URL.revokeObjectURL(this._workletUrl);
      this._workletUrl = null;
    }
    this.analyser = null;
  }
}
