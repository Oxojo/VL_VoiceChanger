"""Incremental WAV-to-WAV RVC adapter (not a causal model).

This accepts arbitrary pieces of 16 kHz mono PCM, retains only recent input
context, and emits *committed* samples.  It still invokes the existing
non-causal VoiceConverter on overlapping windows; it is an I/O foundation
and a measurement target, NOT a low-latency / state-cached RVC inference
implementation.  Call push() from a worker, never from an audio callback.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .audio import SAMPLE_RATE
from .convert import ConvertOptions, VoiceConverter
from .features.cache import StreamingFeatureCache
from .realtime import ChunkConfig, FRAME, _frames


@dataclass
class StreamStats:
    """Statistics for completed 10 ms input frames and inference calls."""

    input_frames: int = 0
    emitted_frames: int = 0
    chunks: int = 0
    process_seconds: float = 0.0
    latencies: list[float] = field(default_factory=list)
    stage_seconds: dict[str, float] = field(default_factory=dict)

    @property
    def input_seconds(self) -> float:
        return self.input_frames / 100.0

    @property
    def rtf(self) -> float:
        return self.process_seconds / self.input_seconds if self.input_frames else float("nan")

    @property
    def max_inference_ms(self) -> float:
        return max(self.latencies, default=0.0) * 1000.0


class LevelNormalizer:
    """区間ごとに、出力の長期音量を入力へゆっくり合わせる。

    変換モデルは入力より小さい音を返すことがある（LLVC は約 6 dB 小さい）。
    発話中だけ入力・出力のパワー包絡を追い、無音ではゲインを保持する。
    出力ピークが上限を超えないようゲインを制限し、クリップはしない。

    圧縮器ではない。音量の急変をならすため、応答は数百 ms 単位。
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        frame_ms: float = 13.0,
        window_ms: float = 400.0,
        min_gain: float = 0.25,
        max_gain: float = 3.0,
        ceiling: float = 0.95,
        gate_db: float = -50.0,
        out_gate_db: float = -60.0,
    ):
        self.frame = max(1, int(round(sample_rate * frame_ms / 1000.0)))
        self.alpha = 1.0 - math.exp(-frame_ms / window_ms)
        self.min_gain = float(min_gain)
        self.max_gain = float(max_gain)
        self.ceiling = float(ceiling)
        self.gate = 10 ** (gate_db / 20.0)
        self.out_gate = 10 ** (out_gate_db / 20.0)
        self.reset()

    def reset(self) -> None:
        self.in_power: float | None = None
        self.out_power: float | None = None
        self.peak = 0.0
        self.gain = 1.0

    def process(self, source: np.ndarray, output: np.ndarray) -> np.ndarray:
        """source と同じ長さの output にゲインを掛けて返す。"""
        src_all = np.asarray(source, dtype=np.float32).reshape(-1)
        out_all = np.asarray(output, dtype=np.float32).reshape(-1)
        size = min(src_all.size, out_all.size)
        if size == 0:
            return out_all
        result = out_all.copy()
        previous = self.gain

        for start in range(0, size, self.frame):
            stop = min(start + self.frame, size)
            src = src_all[start:stop].astype(np.float64)
            out = out_all[start:stop].astype(np.float64)
            in_rms = float(np.sqrt(np.mean(src * src))) if src.size else 0.0
            out_rms = float(np.sqrt(np.mean(out * out))) if out.size else 0.0

            # 入力も出力もある程度の音がある区間だけでレベルを測る。
            if in_rms >= self.gate and out_rms >= self.out_gate:
                self.in_power = self._smooth(self.in_power, in_rms * in_rms)
                self.out_power = self._smooth(self.out_power, out_rms * out_rms)

            target = self.gain
            if self.in_power and self.out_power and self.out_power > 1e-12:
                target = math.sqrt(self.in_power / self.out_power)
            target = min(self.max_gain, max(self.min_gain, target))

            # いまの区間のピークが上限を超えない範囲に抑える。
            peak = float(np.max(np.abs(out))) if out.size else 0.0
            self.peak = max(peak, self.peak * 0.94)  # 13 ms フレームで約 200 ms の減衰
            if self.peak > 1e-6:
                target = min(target, self.ceiling / self.peak)
            target = max(target, 0.05)

            # 下げるときは速く、上げるときはゆっくり（ポンピングを避ける）。
            rate = 0.25 if target < self.gain else 0.03
            self.gain += rate * (target - self.gain)

            gains = np.linspace(previous, self.gain, stop - start, dtype=np.float32)
            result[start:stop] = (out * gains).astype(np.float32)
            previous = self.gain

        if size < out_all.size:
            result[size:] = (out_all[size:] * self.gain).astype(np.float32)
        return np.clip(result, -1.0, 1.0)

    def _smooth(self, value: float | None, current: float) -> float:
        if value is None:
            return current
        return value + self.alpha * (current - value)


class StreamingChunkedConverter:
    """Process incrementally received audio using the *existing* RVC backend.

    push() returns zero or more newly committed output samples.  flush()
    processes the remaining input (dropping <10 ms of trailing source
    samples, as ChunkedConverter does).  Neither method waits for a
    microphone or speaker: the caller owns device I/O and worker queues.

    If inference fails, input remains buffered but no output or completed-
    chunk statistics from that call are committed. Retry with push([]) or
    flush(), respectively, or call reset() to discard the stream. Backend
    internal state is not rolled back.

    After each conversion only the necessary left context is retained.
    The right lookahead is `context_seconds + crossfade_seconds`, in
    addition to the hop needed to assemble one output block.
    """

    def __init__(
        self,
        converter: VoiceConverter,
        config: ChunkConfig | None = None,
        options: ConvertOptions | None = None,
        *, feature_cache: bool = False,
    ) -> None:
        self.converter = converter
        self.config = config or ChunkConfig()
        self.options = options or ConvertOptions(seed=self.config.seed)
        if feature_cache and not callable(getattr(converter, "extract_features", None)):
            raise ValueError("backend does not support streaming feature caching")

        if self.config.hop_seconds <= 0 or self.config.context_seconds < 0 or self.config.crossfade_seconds < 0:
            raise ValueError("hop must be positive; context and crossfade must be nonnegative")
        if self.options.denoise > 0 or self.options.dehum > 0:
            raise ValueError("offline denoise/dehum uses whole-signal statistics or zero-phase filters; disable for streaming")

        self.output_sr = int(self.options.output_sr or self.converter.info.sample_rate)
        if self.output_sr <= 0 or self.output_sr % 100:
            raise ValueError("output sampling rate must be positive and divisible by 100")

        self.samples_per_frame = self.output_sr // 100
        self.hop_frames = _frames(self.config.hop_seconds)
        self.context_frames = _frames(self.config.context_seconds, minimum=0)
        # Do not shrink the user's feature context merely to increase hits.
        self.feature_cache = StreamingFeatureCache(max(10, self.context_frames)) if feature_cache else None
        self.fade_frames = min(
            _frames(self.config.crossfade_seconds, minimum=0),
            max(self.hop_frames - 1, 0),
        )
        self.reset()

    def reset(self) -> None:
        """Reset input/framing state without reloading model weights."""
        self._buffer = np.zeros(0, dtype=np.float32)
        self._unframed = np.zeros(0, dtype=np.float32)
        self._buffer_start = 0  # absolute 10 ms frame index
        self._total_frames = 0
        self._next_frame = 0
        self._pending_fade = np.zeros(0, dtype=np.float32)
        self._closed = False
        self.stats = StreamStats()
        if self.feature_cache is not None:
            self.feature_cache.reset()

    def push(self, samples: np.ndarray) -> np.ndarray:
        """Append arbitrary 16 kHz mono PCM samples and emit ready output."""
        if self._closed:
            raise RuntimeError("stream already flushed; call reset() to reuse it")
        x = np.asarray(samples, dtype=np.float32)
        if x.ndim != 1:
            raise ValueError("expected a one-dimensional mono audio array")
        if x.size:
            pending = np.concatenate((self._unframed, x))
            n = pending.size // FRAME * FRAME
            if n:
                self._buffer = np.concatenate((self._buffer, pending[:n]))
                self._total_frames += n // FRAME
            self._unframed = pending[n:].copy()
            self.stats.input_frames = self._total_frames

        return self._drain(final=False)

    def flush(self) -> np.ndarray:
        """Complete all whole frames; discard a final incomplete 10 ms frame."""
        if self._closed:
            return self._empty()
        output = self._drain(final=True)
        self._closed = True
        self._unframed = self._empty()
        self._pending_fade = self._empty()
        return output

    def _drain(self, *, final: bool) -> np.ndarray:
        # A call may convert several chunks before returning any audio. If a
        # later chunk fails, retain all unreturned audio for retry. These array
        # references are safe snapshots: _convert_chunk replaces buffer/fade
        # arrays rather than modifying them in place.
        checkpoint = (
            self._buffer, self._buffer_start, self._next_frame, self._pending_fade,
            self.stats.chunks, self.stats.emitted_frames, self.stats.process_seconds,
            len(self.stats.latencies),
            self.stats.stage_seconds.copy(),
        )
        feature_checkpoint = self.feature_cache.checkpoint() if self.feature_cache is not None else None
        output = []
        required_future = self.context_frames + self.fade_frames
        try:
            while self._next_frame < self._total_frames:
                end = self._next_frame + self.hop_frames
                if not final and self._total_frames < end + required_future:
                    break
                output.append(self._convert_chunk(min(end, self._total_frames)))
            return self._join(output)
        except Exception:
            (
                self._buffer, self._buffer_start, self._next_frame, self._pending_fade,
                self.stats.chunks, self.stats.emitted_frames, self.stats.process_seconds,
                latency_count,
                self.stats.stage_seconds,
            ) = checkpoint
            del self.stats.latencies[latency_count:]
            if self.feature_cache is not None:
                self.feature_cache.restore(feature_checkpoint)
            raise

    def _convert_chunk(self, end: int) -> np.ndarray:
        start = self._next_frame
        left = max(0, start - self.context_frames)
        right = min(self._total_frames, end + self.context_frames + self.fade_frames)
        start_sample = (left - self._buffer_start) * FRAME
        end_sample = (right - self._buffer_start) * FRAME
        segment = self._buffer[start_sample:end_sample]

        # The current RVC converter refuses source clips shorter than 0.1 s.
        # Only short final tails need padding; trim to the real frame count below.
        if segment.size < int(0.1 * SAMPLE_RATE):
            segment = np.pad(segment, (0, int(0.1 * SAMPLE_RATE) - segment.size))

        t0 = time.perf_counter()
        if self.feature_cache is None:
            out, report = self.converter.convert_array(segment, self.options)
        else:
            out, report = self.converter.convert_array(
                segment, self.options, feature_cache=self.feature_cache, source_frame=left,
            )
        dt = time.perf_counter() - t0

        # The backend sees the *padded* input, which may be longer than the
        # real final segment (<100 ms). Validate against that inference size,
        # not the final committed output size. Large mismatches are an error,
        # not silent audio gaps or time shifts.
        expected_model_samples = (segment.size // FRAME) * self.samples_per_frame
        wanted = (right - left) * self.samples_per_frame
        out = np.asarray(out, dtype=np.float32).reshape(-1)
        if abs(out.size - expected_model_samples) > self.samples_per_frame:
            raise ValueError(
                f"converter returned {out.size} samples; expected {expected_model_samples} "
                "(more than one 10 ms output frame different)"
            )
        if out.size < wanted:
            out = np.pad(out, (0, wanted - out.size))
        else:
            out = out[:wanted]

        # Publish completed-chunk statistics only after validating the result.
        self.stats.chunks += 1
        self.stats.latencies.append(dt)
        self.stats.process_seconds += dt
        timings = getattr(report, "timings", {})
        for stage in ("f0", "contentvec", "synth", "post"):
            if stage in timings:
                self.stats.stage_seconds[stage] = self.stats.stage_seconds.get(stage, 0.0) + timings[stage]

        skip = (start - left) * self.samples_per_frame
        take = (min(end + self.fade_frames, self._total_frames) - start) * self.samples_per_frame
        chunk = out[skip : skip + take].copy()

        # The previous chunk's extra fade overlaps this chunk's opening;
        # emit *exactly* (end-start) new frames, keeping this chunk's tail.
        if self._pending_fade.size:
            n = min(self._pending_fade.size, chunk.size)
            if n:
                fade = np.linspace(0.0, 1.0, n, dtype=np.float32)
                chunk[:n] = self._pending_fade[:n] * (1.0 - fade) + chunk[:n] * fade

        committed = (end - start) * self.samples_per_frame
        emitted = chunk[:committed].copy()
        self._pending_fade = chunk[committed:].copy()
        self._next_frame = end
        self.stats.emitted_frames += end - start

        # Reclaim history; only the previous left context is needed again.
        keep_from = max(0, self._next_frame - self.context_frames)
        discard = (keep_from - self._buffer_start) * FRAME
        if discard:
            self._buffer = self._buffer[discard:].copy()
            self._buffer_start = keep_from
        return emitted

    def _empty(self) -> np.ndarray:
        return np.empty(0, dtype=np.float32)

    def _join(self, pieces: list[np.ndarray]) -> np.ndarray:
        return np.concatenate(pieces) if pieces else self._empty()
