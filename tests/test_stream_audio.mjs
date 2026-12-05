import assert from "node:assert/strict";
import { test } from "node:test";
import { CaptureResampler, PlaybackResampler, StreamPlayer } from "../engine/web/static/stream-audio.js";

function resample(input, sr, sizes) {
  const packets = [];
  const converter = new CaptureResampler(sr, (packet) => packets.push(packet));
  let offset = 0;
  let index = 0;
  while (offset < input.length) {
    const n = sizes[index++ % sizes.length];
    converter.push(input.subarray(offset, offset + n));
    offset += n;
  }
  converter.flush();
  return packets;
}

test("capture phase and packet boundaries survive arbitrary callback splits", () => {
  for (const sr of [16000, 44100, 48000]) {
    const input = Float32Array.from({ length: sr + 113 }, (_, i) => Math.sin(i / 17) * 0.3);
    const baseline = resample(input, sr, [input.length]);
    for (const sizes of [[1], [7], [128], [17, 4096, 3, 128]]) {
      const packets = resample(input, sr, sizes);
      assert.deepEqual(packets, baseline);
      assert.equal(packets.reduce((n, p) => n + p.length, 0), Math.floor(input.length * 16000 / sr));
      assert(packets.slice(0, -1).every((p) => p.length === 320));
    }
  }
});

test("capture averages input samples and preserves DC gain", () => {
  const packets = resample(Float32Array.from({ length: 960 }, (_, i) => i), 48000, [128]);
  assert.equal(packets.length, 1);
  // 127 タップの線形位相 FIR は 63 サンプル（48 kHz で 1.3 ms）遅延する。
  // その後は傾き 3 のランプがそのまま保たれる。
  for (let i = 43; i < 320; i++) {
    assert(Math.abs(packets[0][i] - (3 * i + 1 - 63)) < 1e-3, `sample ${i}: ${packets[0][i]}`);
  }
  for (const sr of [44100, 48000]) {
    const dc = resample(new Float32Array(sr).fill(0.25), sr, [128]);
    assert.equal(dc.length, 50);
    const flat = dc.flatMap((p) => Array.from(p));
    // 先頭は FIR の過渡。その後は DC 利得 1 で 0.25 が保たれる。
    assert(flat.slice(200).every((x) => Math.abs(x - 0.25) < 1e-6));
    // ステップ入力では FIR のリンギングで 0.25 を少し超える（約 9%）。
    assert(flat.slice(0, 200).every((x) => Math.abs(x) <= 0.3));
  }
});

function toneRms(packets, skip = 160) {
  let sum = 0;
  let count = 0;
  let seen = 0;
  // フィルタの過渡（先頭 160 サンプル = 10 ms）を除いて評価する。
  for (const packet of packets) {
    for (const x of packet) {
      seen += 1;
      if (seen <= skip) continue;
      sum += x * x;
      count += 1;
    }
  }
  return Math.sqrt(sum / Math.max(count, 1));
}

test("capture rejects content that would alias above 8 kHz", () => {
  for (const sr of [48000, 44100]) {
    for (const freq of [12000, 15000]) {
      const input = Float32Array.from({ length: sr }, (_, i) => 0.5 * Math.sin(2 * Math.PI * freq * i / sr));
      const rms = toneRms(resample(input, sr, [128]));
      // 旧実装（3 サンプル平均）は 12 kHz を -9.5 dB しか落とさず、4 kHz に折り返していた。
      assert(rms < 0.5 * Math.SQRT1_2 * 0.01, `${sr} Hz, ${freq} Hz tone leaked: ${rms}`);
    }
  }
});

test("capture keeps in-band tones at unity gain", () => {
  for (const sr of [48000, 44100]) {
    const input = Float32Array.from({ length: sr }, (_, i) => 0.5 * Math.sin(2 * Math.PI * 1000 * i / sr));
    const rms = toneRms(resample(input, sr, [128]));
    const expected = 0.5 * Math.SQRT1_2;
    assert(Math.abs(rms - expected) / expected < 0.02, `${sr} Hz: ${rms} vs ${expected}`);
  }
});

test("flush emits a partial packet only once without extra samples", () => {
  const packets = [];
  const converter = new CaptureResampler(48000, (p) => packets.push(p));
  converter.push(new Float32Array(301));
  converter.flush();
  converter.flush();
  assert.equal(packets.length, 1);
  assert.equal(packets[0].length, 100);
});

test("transferring a packet does not detach subsequent capture buffers", () => {
  const packets = [];
  const converter = new CaptureResampler(48000, (packet) => {
    packets.push(structuredClone(packet, { transfer: [packet.buffer] }));
  });
  converter.push(new Float32Array(48000).fill(0.25));
  converter.flush();
  assert.equal(packets.length, 50);
  assert(packets.every((p) => p.length === 320));
  // 先頭 200 サンプルは FIR の立ち上がり。以降は DC がそのまま通る。
  assert(packets.slice(1).every((p) => p.every((x) => Math.abs(x - 0.25) < 1e-6)));
});

test("playback resampling keeps phase across packets and matches one pass", () => {
  const sr = 16000;
  const outSr = 48000;
  const input = Float32Array.from({ length: 208 * 40 }, (_, i) => Math.sin(2 * Math.PI * 220 * i / sr) * 0.5);
  const chunked = [];
  const resampler = new PlaybackResampler(sr, outSr);
  for (let i = 0; i < input.length; i += 208) chunked.push(resampler.process(input.subarray(i, i + 208)));
  const joined = new Float32Array(chunked.reduce((n, c) => n + c.length, 0));
  let offset = 0;
  for (const c of chunked) { joined.set(c, offset); offset += c.length; }
  const once = new PlaybackResampler(sr, outSr).process(input);
  assert(Math.abs(joined.length - once.length) <= 1, `${joined.length} vs ${once.length}`);
  for (let i = 0; i < Math.min(joined.length, once.length); i++) {
    assert(Math.abs(joined[i] - once[i]) < 1e-6, `sample ${i}: ${joined[i]} vs ${once[i]}`);
  }
});

test("player resamples to the context rate instead of passing 16 kHz buffers", () => {
  const context = fakeContext();
  context.sampleRate = 48000;
  const player = new StreamPlayer(context, 16000);
  player.enqueue(new Float32Array(208).fill(0.2));
  player.enqueue(new Float32Array(416).fill(0.2));
  assert.deepEqual(context.buffers.map((b) => b.sr), [48000, 48000]);
  assert.deepEqual(context.buffers.map((b) => b.length), [624, 1248]);
  assert.equal(player.samples, 624); // 診断用のカウントは元の 16 kHz サンプル数
  assert(Math.abs(context.sources[1].startTime - (context.sources[0].startTime + 624 / 48000)) < 1e-9);
  assert.equal(player.underruns, 0);
});

function fakeContext() {
  const context = {
    currentTime: 1, destination: {}, buffers: [], sources: [],
    createBuffer(channels, length, sr) {
      const buffer = { channels, length, sr, copyToChannel(samples) { this.data = samples.slice(); } };
      this.buffers.push(buffer);
      return buffer;
    },
    createBufferSource() {
      const source = {
        connect() {}, disconnect() { this.disconnected = true; },
        start(time) { this.startTime = time; }, stop() { this.stopped = true; },
      };
      this.sources.push(source);
      return source;
    },
  };
  return context;
}

test("playback schedules contiguous audio at the negotiated sample rate", () => {
  const context = fakeContext();
  const player = new StreamPlayer(context, 48000);
  player.enqueue(new Float32Array(9600).fill(0.2));
  context.currentTime = 1.24; // still buffered: do not insert another 50 ms gap
  player.enqueue(new Float32Array(4800).fill(0.4));
  assert.equal(context.sources[0].startTime, 1.05);
  assert.equal(context.sources[1].startTime, 1.25);
  assert.equal(player.samples, 14400);
  assert.equal(player.underruns, 0);
  assert.deepEqual(context.buffers.map((b) => b.sr), [48000, 48000]);
  assert.equal(context.buffers[0].data[0], Math.fround(0.2));
  context.sources[0].onended();
  assert.equal(player.sources.size, 1);
  player.stop();
  assert.equal(player.sources.size, 0);
  assert(context.sources[1].stopped);
  assert.equal(player.queuedSeconds, 0);
});

test("playback counts underruns and rejects excessive queued latency", () => {
  const context = fakeContext();
  const player = new StreamPlayer(context, 16000, 1);
  player.enqueue(new Float32Array(8000));
  context.currentTime = 2;
  player.enqueue(new Float32Array(8000));
  assert.equal(player.underruns, 1);
  assert.equal(context.sources[1].startTime, 2.05);
  assert.throws(() => player.enqueue(new Float32Array(16000)), /再生待ち/);
  assert.equal(player.sources.size, 2);
  player.stop();
});

test("playback cushion covers LLVC packet jitter without changing RVC default", () => {
  const context = fakeContext();
  const player = new StreamPlayer(context, 16000, 3, .015);
  player.enqueue(new Float32Array(208));
  assert.equal(context.sources[0].startTime, 1.015);
  context.currentTime = 1.02;
  player.enqueue(new Float32Array(208));
  assert(Math.abs(context.sources[1].startTime - 1.028) < 1e-9);
});
