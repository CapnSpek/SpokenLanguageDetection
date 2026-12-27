/**
 * 60 fps reactive audio visualizer rendering smooth layered waveform ribbons
 * and symmetric frequency bars on a high-DPI HTML5 canvas.
 */

export class AudioVisualizer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.analyser = null;
    this.timeData = null;
    this.freqData = null;
    this.rafId = null;
    this.phase = 0;
    this.energySmooth = 0;

    this._onResize = () => this._resize();
    window.addEventListener("resize", this._onResize);
    this._resize();
    this.startLoop();
  }

  setAnalyser(analyser) {
    this.analyser = analyser;
    if (analyser) {
      this.timeData = new Float32Array(analyser.fftSize);
      this.freqData = new Uint8Array(analyser.frequencyBinCount);
    } else {
      this.timeData = null;
      this.freqData = null;
    }
  }

  _resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = this.canvas.getBoundingClientRect();
    this.width = Math.max(1, rect.width);
    this.height = Math.max(1, rect.height);
    this.canvas.width = Math.round(this.width * dpr);
    this.canvas.height = Math.round(this.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  startLoop() {
    if (this.rafId !== null) return;
    const tick = () => {
      this._draw();
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  _accentColors() {
    const styles = getComputedStyle(document.body);
    return {
      primary: styles.getPropertyValue("--accent").trim() || "#6366f1",
      secondary: styles.getPropertyValue("--accent-2").trim() || "#38bdf8",
    };
  }

  _draw() {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    const midY = h / 2;
    const { primary, secondary } = this._accentColors();

    ctx.clearRect(0, 0, w, h);
    this.phase += 0.035;

    let rms = 0;
    if (this.analyser && this.timeData && this.freqData) {
      this.analyser.getFloatTimeDomainData(this.timeData);
      this.analyser.getByteFrequencyData(this.freqData);
      let sumSq = 0;
      for (let i = 0; i < this.timeData.length; i += 4) {
        sumSq += this.timeData[i] * this.timeData[i];
      }
      rms = Math.sqrt(sumSq / (this.timeData.length / 4));
    }

    const targetEnergy = this.analyser ? Math.min(1, rms * 6.5) : 0.06;
    this.energySmooth += (targetEnergy - this.energySmooth) * 0.16;

    // 1. Subtle symmetric equalizer lines behind the ribbon
    const barCount = 44;
    const gap = w / (barCount + 6);
    const startX = gap * 3;
    ctx.save();
    for (let i = 0; i < barCount; i++) {
      const distFromCenter = Math.abs(i - (barCount - 1) / 2) / (barCount / 2);
      const envelope = Math.cos(distFromCenter * Math.PI * 0.48);

      let mag = 0.08 + 0.06 * Math.sin(this.phase * 1.4 + i * 0.35);
      if (this.freqData) {
        const bin = Math.min(this.freqData.length - 1, Math.floor((i / barCount) * 180) + 2);
        mag = Math.max(mag, (this.freqData[bin] / 255) * 0.92);
      }

      const barH = Math.max(4, mag * envelope * (h * 0.72));
      const x = startX + i * gap;
      ctx.strokeStyle = primary;
      ctx.globalAlpha = 0.18 + mag * 0.35;
      ctx.lineWidth = 2.5;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(x, midY - barH / 2);
      ctx.lineTo(x, midY + barH / 2);
      ctx.stroke();
    }
    ctx.restore();

    // 2. Three layered fluid audio waveform lines
    const grad = ctx.createLinearGradient(0, 0, w, 0);
    grad.addColorStop(0, "rgba(255,255,255,0)");
    grad.addColorStop(0.2, primary);
    grad.addColorStop(0.5, secondary);
    grad.addColorStop(0.8, primary);
    grad.addColorStop(1, "rgba(255,255,255,0)");

    const layers = [
      { amp: 1.0, freq: 1.0, alpha: 0.95, width: 2.6, shift: 0 },
      { amp: 0.65, freq: 1.45, alpha: 0.48, width: 1.8, shift: 1.3 },
      { amp: 0.38, freq: 2.1, alpha: 0.28, width: 1.3, shift: 2.6 },
    ];

    const points = 120;
    for (const layer of layers) {
      ctx.save();
      ctx.strokeStyle = grad;
      ctx.globalAlpha = layer.alpha;
      ctx.lineWidth = layer.width;
      ctx.beginPath();

      for (let i = 0; i <= points; i++) {
        const t = i / points;
        const x = t * w;
        const windowEnv = Math.sin(t * Math.PI); // taper smoothly to edges

        let sampleOffset = 0;
        if (this.timeData && this.analyser) {
          const idx = Math.min(this.timeData.length - 1, Math.floor(t * this.timeData.length));
          sampleOffset = this.timeData[idx] * (h * 0.85) * layer.amp;
        }

        const carrier =
          Math.sin(t * Math.PI * 4 * layer.freq + this.phase * (1 + layer.shift * 0.25) + layer.shift) *
          (6 + this.energySmooth * (h * 0.28)) *
          layer.amp;

        const y = midY + (carrier + sampleOffset * 0.55) * windowEnv;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    }
  }
}
