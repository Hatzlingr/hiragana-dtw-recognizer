/**
 * Reusable Pointer-Event HTML5 Canvas for multi-stroke Hiragana input.
 * Stores coordinates in top-left (0, 0), Y-downward logical space as strict
 * 2-element numeric arrays: [[[x, y], ...], ...].
 */
(function (global) {
  "use strict";

  const STROKE_COLORS = [
    "#1f1b16", // stroke 1: sumi ink
    "#26466d", // stroke 2: aizome indigo
    "#b83b2a", // stroke 3: shu vermilion
    "#1f6f4a", // stroke 4: matsu pine
    "#6b446d", // stroke 5+: plum
  ];

  class StrokeCanvas {
    /**
     * @param {HTMLCanvasElement} canvas
     * @param {{ onChange?: (strokes: number[][][]) => void, logicalSize?: number, minStrokeLength?: number }} [options]
     */
    constructor(canvas, options = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.onChange = typeof options.onChange === "function" ? options.onChange : null;
      this.logicalSize = options.logicalSize || 360;
      this.minStrokeLength =
        typeof options.minStrokeLength === "number" ? options.minStrokeLength : 6;

      /** @type {number[][][]} */
      this.strokes = [];
      /** @type {number[][] | null} */
      this.currentStroke = null;
      this.activePointerId = null;

      this._setupHiDPI();
      this._bindEvents();
      this.render();
    }

    _setupHiDPI() {
      const dpr = Math.max(window.devicePixelRatio || 1, 1);
      this.canvas.width = Math.round(this.logicalSize * dpr);
      this.canvas.height = Math.round(this.logicalSize * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    _getLogicalPoint(evt) {
      const rect = this.canvas.getBoundingClientRect();
      const scaleX = this.logicalSize / rect.width;
      const scaleY = this.logicalSize / rect.height;
      const x = Math.round((evt.clientX - rect.left) * scaleX * 100) / 100;
      const y = Math.round((evt.clientY - rect.top) * scaleY * 100) / 100;
      return [
        Math.max(0, Math.min(this.logicalSize, x)),
        Math.max(0, Math.min(this.logicalSize, y)),
      ];
    }

    _strokeLength(stroke) {
      if (!stroke || stroke.length < 2) return 0;
      let total = 0;
      for (let i = 1; i < stroke.length; i++) {
        const dx = stroke[i][0] - stroke[i - 1][0];
        const dy = stroke[i][1] - stroke[i - 1][1];
        total += Math.hypot(dx, dy);
      }
      return total;
    }

    _bindEvents() {
      this.canvas.addEventListener("pointerdown", (evt) => {
        if (evt.button !== 0 && evt.pointerType === "mouse") return;
        evt.preventDefault();
        if (this.activePointerId !== null) return;

        this.activePointerId = evt.pointerId;
        if (typeof this.canvas.setPointerCapture === "function") {
          try {
            this.canvas.setPointerCapture(evt.pointerId);
          } catch (_) {
            // Ignore capture errors on synthetic events
          }
        }

        const pt = this._getLogicalPoint(evt);
        this.currentStroke = [pt];
        this.strokes.push(this.currentStroke);
        this.render();
        this._notify();
      });

      this.canvas.addEventListener("pointermove", (evt) => {
        if (this.activePointerId !== evt.pointerId || !this.currentStroke) return;
        evt.preventDefault();

        const pt = this._getLogicalPoint(evt);
        const last = this.currentStroke[this.currentStroke.length - 1];
        const dx = pt[0] - last[0];
        const dy = pt[1] - last[1];
        if (dx * dx + dy * dy < 2.25) return; // filter < 1.5px jitter

        this.currentStroke.push(pt);
        this.render();
      });

      const finishStroke = (evt) => {
        if (this.activePointerId !== evt.pointerId) return;
        const finished = this.currentStroke;
        this.activePointerId = null;
        this.currentStroke = null;

        // Discard accidental stray micro-taps (< 6 px in 360x360 logical space)
        if (finished && this._strokeLength(finished) < this.minStrokeLength) {
          const idx = this.strokes.lastIndexOf(finished);
          if (idx !== -1) {
            this.strokes.splice(idx, 1);
          }
        }

        this.render();
        this._notify();
      };

      this.canvas.addEventListener("pointerup", finishStroke);
      this.canvas.addEventListener("pointercancel", finishStroke);
      this.canvas.addEventListener("pointerleave", (evt) => {
        // Only end if pointer capture isn't active
        if (
          this.activePointerId === evt.pointerId &&
          (!this.canvas.hasPointerCapture || !this.canvas.hasPointerCapture(evt.pointerId))
        ) {
          finishStroke(evt);
        }
      });
    }

    _notify() {
      if (this.onChange) {
        this.onChange(this.getStrokes());
      }
    }

    _drawGuideGrid() {
      const ctx = this.ctx;
      const size = this.logicalSize;
      const mid = size / 2;
      const pad = 28;

      ctx.save();
      ctx.fillStyle = "#fdfbf7";
      ctx.fillRect(0, 0, size, size);

      // Subtle inner frame (genkouyoushi writing box)
      ctx.strokeStyle = "rgba(31, 27, 22, 0.08)";
      ctx.lineWidth = 1;
      ctx.strokeRect(pad, pad, size - pad * 2, size - pad * 2);

      // Subtle Japanese practice-box center crosshairs
      ctx.strokeStyle = "rgba(31, 27, 22, 0.11)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(mid, pad);
      ctx.lineTo(mid, size - pad);
      ctx.moveTo(pad, mid);
      ctx.lineTo(size - pad, mid);
      ctx.stroke();
      ctx.restore();
    }

    render() {
      const ctx = this.ctx;
      this._drawGuideGrid();

      this.strokes.forEach((stroke, idx) => {
        if (!stroke || stroke.length === 0) return;
        const color = STROKE_COLORS[idx % STROKE_COLORS.length];

        ctx.save();
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 5.5;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";

        if (stroke.length === 1) {
          ctx.beginPath();
          ctx.arc(stroke[0][0], stroke[0][1], 3, 0, Math.PI * 2);
          ctx.fill();
        } else {
          ctx.beginPath();
          ctx.moveTo(stroke[0][0], stroke[0][1]);
          for (let i = 1; i < stroke.length; i++) {
            ctx.lineTo(stroke[i][0], stroke[i][1]);
          }
          ctx.stroke();
        }

        // Subtle stroke-number badge at starting point
        const [sx, sy] = stroke[0];
        ctx.beginPath();
        ctx.arc(sx, sy, 4, 0, Math.PI * 2);
        ctx.fillStyle = "#fdfbf7";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = color;
        ctx.stroke();

        const label = String(idx + 1);
        const lx = Math.min(this.logicalSize - 14, sx + 10);
        const ly = Math.max(14, sy - 6);
        ctx.font = '500 12px "IBM Plex Mono", ui-monospace, monospace';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "rgba(253, 251, 247, 0.92)";
        ctx.beginPath();
        ctx.arc(lx, ly, 8.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = color;
        ctx.fillText(label, lx, ly + 0.5);
        ctx.restore();
      });
    }

    getStrokes() {
      return this.strokes
        .filter((s) => s.length > 0)
        .map((s) => s.map((pt) => [pt[0], pt[1]]));
    }

    getStrokeCount() {
      return this.strokes.filter((s) => s.length > 0).length;
    }

    undo() {
      if (this.strokes.length === 0) return;
      this.strokes.pop();
      this.currentStroke = null;
      this.activePointerId = null;
      this.render();
      this._notify();
    }

    clear() {
      this.strokes = [];
      this.currentStroke = null;
      this.activePointerId = null;
      this.render();
      this._notify();
    }
  }

  global.StrokeCanvas = StrokeCanvas;
})(window);
