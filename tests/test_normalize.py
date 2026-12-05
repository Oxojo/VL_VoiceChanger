"""出力音量の正規化（engine/streaming.py の LevelNormalizer）のテスト。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.streaming import LevelNormalizer  # noqa: E402

SR = 16000


def _tone(seconds: float, amp: float, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _run(normalizer: LevelNormalizer, source: np.ndarray, output: np.ndarray, frame: int = 208) -> np.ndarray:
    return np.concatenate([
        normalizer.process(source[i:i + frame], output[i:i + frame])
        for i in range(0, source.size, frame)
    ])


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


class TestLevelNormalizer(unittest.TestCase):
    def test_quiet_output_is_raised_toward_input_level(self) -> None:
        source = _tone(3.0, 0.10)
        output = _tone(3.0, 0.05)
        result = _run(LevelNormalizer(), source, output)
        # 立ち上がりの追従分を除いて、後半 1 秒で比べる。
        tail = slice(SR * 2, SR * 3)
        self.assertAlmostEqual(_rms(result[tail]) / _rms(source[tail]), 1.0, delta=0.15)

    def test_equal_levels_are_left_alone(self) -> None:
        source = _tone(2.0, 0.1)
        result = _run(LevelNormalizer(), source, source.copy())
        tail = slice(SR, SR * 2)
        self.assertAlmostEqual(_rms(result[tail]) / _rms(source[tail]), 1.0, delta=0.05)

    def test_loud_output_is_attenuated(self) -> None:
        source = _tone(2.0, 0.1)
        output = _tone(2.0, 0.4)
        result = _run(LevelNormalizer(), source, output)
        tail = slice(SR, SR * 2)
        self.assertAlmostEqual(_rms(result[tail]) / _rms(source[tail]), 1.0, delta=0.25)

    def test_silence_does_not_raise_gain(self) -> None:
        normalizer = LevelNormalizer()
        normalizer.process(np.zeros(208, dtype=np.float32), np.zeros(208, dtype=np.float32))
        gain = normalizer.gain
        for _ in range(50):
            normalizer.process(np.zeros(208, dtype=np.float32), np.zeros(208, dtype=np.float32))
        self.assertAlmostEqual(normalizer.gain, gain, places=6)
        self.assertAlmostEqual(normalizer.gain, 1.0, places=6)

    def test_peak_ceiling_prevents_clipping(self) -> None:
        source = _tone(2.0, 0.9)
        output = _tone(2.0, 0.9)
        result = _run(LevelNormalizer(), source, output)
        self.assertLessEqual(float(np.abs(result).max()), 1.0)
        self.assertLessEqual(float(np.abs(result).max()), 0.96)

    def test_gain_changes_are_ramped_between_frames(self) -> None:
        normalizer = LevelNormalizer()
        # 定常信号でゲイン変化だけを見る。フレーム境界に段差が出ないこと。
        source = np.full(SR, 0.1, dtype=np.float32)
        output = np.full(SR, 0.05, dtype=np.float32)
        result = _run(normalizer, source, output)
        self.assertLess(float(np.abs(np.diff(result)).max()), 1e-3)
        self.assertGreater(float(result[-1]), float(result[0]))

    def test_reset_restores_unity_gain(self) -> None:
        normalizer = LevelNormalizer()
        _run(normalizer, _tone(1.0, 0.1), _tone(1.0, 0.02))
        self.assertGreater(normalizer.gain, 1.5)
        normalizer.reset()
        self.assertEqual(normalizer.gain, 1.0)


if __name__ == "__main__":
    unittest.main()
