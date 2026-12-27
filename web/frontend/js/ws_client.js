/**
 * WebSocket streaming client for real-time audio PCM upload and JSON prediction events.
 */

export class LanguageWSClient {
  constructor({ onMessage, onStateChange } = {}) {
    this.onMessage = onMessage || (() => {});
    this.onStateChange = onStateChange || (() => {});
    this.ws = null;
  }

  _buildUrl() {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}/ws/detect`;
  }

  connect() {
    return new Promise((resolve, reject) => {
      this.onStateChange("connecting");
      const ws = new WebSocket(this._buildUrl());
      ws.binaryType = "arraybuffer";
      this.ws = ws;

      let settled = false;
      ws.onopen = () => {
        settled = true;
        this.onStateChange("live");
        resolve();
      };

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          this.onMessage(data);
        } catch (_) {
          // Ignore malformed frames
        }
      };

      ws.onerror = () => {
        this.onStateChange("error");
        if (!settled) {
          settled = true;
          reject(new Error("Could not connect to prediction WebSocket."));
        }
      };

      ws.onclose = () => {
        this.onStateChange("idle");
        this.ws = null;
      };
    });
  }

  sendPcm(float32Array) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(float32Array.buffer);
    }
  }

  sendConfig(threshold) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "config", threshold }));
    }
  }

  sendReset() {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: "reset" }));
    }
  }

  disconnect() {
    if (this.ws) {
      try {
        this.ws.close(1000, "Client stopped listening");
      } catch (_) {}
      this.ws = null;
    }
    this.onStateChange("idle");
  }
}
