// Stateful resampling: phase and partial packets survive callbacks.
// Keeping this independent of browser globals also permits deterministic tests.
//
// Decimation needs an anti-alias low-pass before dropping samples. Averaging
// three 48 kHz samples attenuates 8 kHz by only ~3.5 dB, so microphone hiss
// above 8 kHz folds back into the speech band and sounds like broadband noise.
// The FIR below puts 8 kHz and above well below -40 dB.
const FIR_TAPS = 127;
const FIR_BETA = 8.5;
const FIR_CUTOFF_HZ = 7200;

function besselI0(x) {
  let sum = 1;
  let term = 1;
  for (let k = 1; k < 50; k += 1) {
    term *= (x / (2 * k)) ** 2;
    sum += term;
    if (term < sum * 1e-12) break;
  }
  return sum;
}

export function lowpassCoefficients(rate, cutoff = FIR_CUTOFF_HZ, taps = FIR_TAPS) {
  const mid = (taps - 1) / 2;
  const fc = Math.min(cutoff, rate * 0.45) / rate;
  const h = new Float64Array(taps);
  const norm = besselI0(FIR_BETA);
  let total = 0;
  for (let i = 0; i < taps; i += 1) {
    const k = i - mid;
    const sinc = k === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * k) / (Math.PI * k);
    const r = k / mid;
    const window = besselI0(FIR_BETA * Math.sqrt(Math.max(0, 1 - r * r))) / norm;
    h[i] = sinc * window;
    total += h[i];
  }
  for (let i = 0; i < taps; i += 1) h[i] /= total;
  return h;
}

export class CaptureResampler {
  constructor(inputRate, onPacket, packetSamples = 320) {
    this.ratio = inputRate / 16000;
    this.remaining = this.ratio;
    this.sum = 0;
    this.packet = new Float32Array(packetSamples);
    this.offset = 0;
    this.onPacket = onPacket;
    this.filter = lowpassCoefficients(inputRate);
    this.history = new Float64Array(this.filter.length);
    this.historyPos = 0;
  }

  push(samples) {
    const h = this.filter;
    const taps = h.length;
    const history = this.history;
    for (const sample of samples) {
      history[this.historyPos] = sample;
      let filtered = 0;
      let index = this.historyPos;
      for (let k = 0; k < taps; k += 1) {
        filtered += h[k] * history[index];
        index = index === 0 ? taps - 1 : index - 1;
      }
      this.historyPos = this.historyPos + 1 === taps ? 0 : this.historyPos + 1;
      this.accumulate(filtered);
    }
  }

  accumulate(sample) {
    let available = 1;
    while (available > 1e-9) {
      const weight = Math.min(available, this.remaining);
      this.sum += sample * weight;
      available -= weight;
      this.remaining -= weight;
      if (this.remaining < 1e-9) {
        this.packet[this.offset++] = this.sum / this.ratio;
        this.sum = 0;
        this.remaining = this.ratio;
        if (this.offset === this.packet.length) {
          const completed = this.packet;
          this.packet = new Float32Array(completed.length);
          this.offset = 0;
          // postMessage may transfer/detach completed.buffer immediately.
          this.onPacket(completed);
        }
      }
    }
  }

  flush() {
    if (this.offset) this.onPacket(this.packet.slice(0, this.offset));
    this.offset = 0;
  }
}

// 低いレートのバッファをそのまま Web Audio に渡すと、AudioBufferSourceNode ごとに
// リサンプルされ、13 ms のような短いバッファでは継ぎ目がプツプツ音になる。
// ここでコンテキストのレートへ位相を引き継いで変換し、継ぎ目を作らない。
export class PlaybackResampler {
  constructor(sourceRate, targetRate) {
    this.ratio = sourceRate / targetRate;
    this.pos = 0;
    this.prev = 0;
    this.started = false;
  }

  process(input) {
    if (this.ratio === 1 || !input.length) return input;
    if (!this.started) {
      this.prev = input[0];
      this.started = true;
    }
    const src = new Float32Array(input.length + 1);
    src[0] = this.prev;
    src.set(input, 1);
    const ratio = this.ratio;
    const out = new Float32Array(Math.ceil(input.length / ratio) + 1);
    let pos = this.pos;
    let count = 0;
    // 浮動小数の誤差で境界ちょうどの位置を 1 サンプル余計に出すのを防ぐ。
    // 境界のサンプルは次回の呼び出しで同じ位置から出力されるため欠落しない。
    while (count < out.length && pos < src.length - 1 - 1e-9) {
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const a = src[idx];
      out[count] = a + (src[idx + 1] - a) * frac;
      pos += ratio;
      count += 1;
    }
    this.pos = pos - (src.length - 1);
    this.prev = input[input.length - 1];
    return out.subarray(0, count);
  }
}

export class StreamPlayer {
  constructor(context, sampleRate, maxSeconds = 3, leadSeconds = 0.05) {
    this.context = context;
    this.sourceRate = sampleRate;
    // コンテキストのレートへ自分で変換し、バッファごとの再サンプルを避ける。
    this.sampleRate = context.sampleRate || sampleRate;
    this.resampler = new PlaybackResampler(sampleRate, this.sampleRate);
    this.maxSeconds = maxSeconds;
    this.leadSeconds = leadSeconds;
    this.nextTime = 0;
    this.sources = new Set();
    this.underruns = 0;
    this.samples = 0;
  }

  get queuedSeconds() {
    return Math.max(0, this.nextTime - this.context.currentTime);
  }

  enqueue(samples) {
    if (!samples.length) return;
    const seconds = samples.length / this.sourceRate;
    if (this.queuedSeconds + seconds > this.maxSeconds) {
      throw new Error("再生待ちが長すぎます。設定を見直して再開してください");
    }
    const firstSample = this.samples;
    const converted = this.resampler.process(samples);
    const now = this.context.currentTime;
    if (this.samples && this.nextTime < now) this.underruns += 1;
    const start = this.samples && this.nextTime >= now ? this.nextTime : now + this.leadSeconds;
    const buffer = this.context.createBuffer(1, converted.length, this.sampleRate);
    buffer.copyToChannel(converted, 0);
    const source = this.context.createBufferSource();
    source.buffer = buffer;
    source.connect(this.context.destination);
    this.sources.add(source);
    source.onended = () => { this.sources.delete(source); source.disconnect(); };
    source.start(start);
    this.nextTime = start + converted.length / this.sampleRate;
    this.samples += samples.length;
    return { startTime: start, graphTime: now, firstSample, samples: samples.length };
  }

  stop() {
    for (const source of this.sources) {
      source.onended = null;
      source.stop();
      source.disconnect();
    }
    this.sources.clear();
    this.nextTime = 0;
  }
}
