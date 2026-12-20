"""Multi-track podcast audio alignment tool supporting both acoustic bleed and remote turn-taking."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from scipy import signal

from podcast_copilot.tools.base import BaseTool, ToolContext, ToolResult
from podcast_copilot.tools.inspect import probe_audio_file

_WAVEFORM_SR = 4000
_VAD_SR = 1000
_MAX_WAVEFORM_SEC = 600.0
_CONFIDENCE_THRESHOLD = 0.40
_MAX_SANE_DRIFT_MS_PER_MIN = 200.0


class TrackAlignmentResult(BaseModel):
    """Alignment result for one track relative to the reference track."""

    source_path: str
    aligned_path: str
    speaker_hint: str | None = None
    is_reference: bool = False
    shift_sec: float
    confidence: float
    method: str
    low_confidence: bool = False
    drift_ms_per_min: float | None = None


class AlignTracksArgs(BaseModel):
    """Arguments for the align_tracks tool."""

    paths: list[str] | None = Field(
        default=None,
        description=(
            "Optional list of track paths to align. Defaults to all input tracks "
            "registered in the current episode workspace."
        ),
    )
    reference_index: int = Field(
        default=0,
        ge=0,
        description="Zero-based index of the reference track (default 0).",
    )
    max_offset_sec: float = Field(
        default=30.0,
        gt=0.0,
        le=600.0,
        description="Maximum absolute time offset (in seconds) to search.",
    )
    manual_offsets: dict[str, float] | None = Field(
        default=None,
        description=(
            "Optional manual shift overrides in seconds keyed by filename or full path. "
            "Positive values prepend silence; negative values trim the track start."
        ),
    )
    create_preview_mix: bool = Field(
        default=True,
        description="Whether to also render a preview mix WAV of all aligned tracks.",
    )


def _decode_mono_float32(
    path: Path,
    *,
    ffmpeg_bin: str,
    sample_rate: int,
    max_seconds: float | None = None,
) -> np.ndarray:
    cmd = [ffmpeg_bin, "-nostdin", "-v", "error"]
    if max_seconds is not None:
        cmd.extend(["-t", f"{max_seconds:.3f}"])
    cmd.extend(
        [
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "-",
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Failed to decode audio '{path.name}': {err}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _bandpass_speech(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    if samples.size < 64:
        return samples
    high_cut = min(3400.0, sample_rate * 0.45)
    sos = signal.butter(4, [250.0, high_cut], btype="bandpass", fs=sample_rate, output="sos")
    filtered = signal.sosfiltfilt(sos, samples.astype(np.float64))
    return filtered.astype(np.float32)


def _compute_psr(score_window: np.ndarray, peak_idx: int, guard_bins: int) -> float:
    """Compute robust Peak-to-Sidelobe Ratio outside the peak guard neighborhood."""
    peak_val = float(score_window[peak_idx])
    mask = np.ones(score_window.size, dtype=bool)
    lo = max(0, peak_idx - guard_bins)
    hi = min(score_window.size, peak_idx + guard_bins + 1)
    mask[lo:hi] = False
    sidelobes = score_window[mask]
    if sidelobes.size < 8:
        return 0.0
    med = float(np.median(sidelobes))
    mad = float(np.median(np.abs(sidelobes - med)))
    robust_std = 1.4826 * mad
    if robust_std < 1e-12:
        robust_std = float(np.std(sidelobes))
    if robust_std < 1e-12:
        return 0.0
    return (peak_val - med) / robust_std


def _correlate_with_lag_limit(
    ref: np.ndarray,
    target: np.ndarray,
    *,
    rate_hz: float,
    max_offset_sec: float,
    mode: str = "abs_max",
    baseline_sec: float | None = None,
) -> tuple[float, float]:
    """Return (shift_sec, psr) where positive shift_sec means target needs leading silence.

    mode:
        - 'abs_max': strongest |corr| peak (waveform bleed / phase-invariant sync clap)
        - 'pos_max': strongest positive peak (RMS envelope bleed)
        - 'neg_min': deepest negative trough (turn-taking VAD anti-correlation)
    """
    ref_z = ref - float(np.mean(ref))
    tgt_z = target - float(np.mean(target))
    if float(np.linalg.norm(ref_z)) < 1e-8 or float(np.linalg.norm(tgt_z)) < 1e-8:
        return 0.0, 0.0

    corr = signal.correlate(ref_z, tgt_z, mode="full", method="fft")
    lags = signal.correlation_lags(ref_z.size, tgt_z.size, mode="full")

    max_lag = round(max_offset_sec * rate_hz)
    valid = (lags >= -max_lag) & (lags <= max_lag)
    corr_win = corr[valid]
    lags_win = lags[valid]
    if corr_win.size == 0:
        return 0.0, 0.0

    if mode == "abs_max":
        score_all = np.abs(corr)
        score_win = np.abs(corr_win)
    elif mode == "neg_min":
        score_all = -corr
        score_win = -corr_win
    else:
        score_all = corr
        score_win = corr_win

    peak_idx = int(np.argmax(score_win))
    peak_lag = int(lags_win[peak_idx])
    peak_val = float(score_win[peak_idx])
    guard_sec = 2.0 if mode == "neg_min" else 0.05
    guard_bins = max(4, round(guard_sec * rate_hz))

    if baseline_sec is not None and baseline_sec > max_offset_sec:
        base_lag = round(baseline_sec * rate_hz)
        base_mask = (lags >= -base_lag) & (lags <= base_lag) & (np.abs(lags - peak_lag) > guard_bins)
        sidelobes = score_all[base_mask]
        if sidelobes.size >= 8:
            med = float(np.median(sidelobes))
            mad = float(np.median(np.abs(sidelobes - med)))
            robust_std = 1.4826 * mad if mad > 1e-12 else float(np.std(sidelobes))
            psr = (peak_val - med) / robust_std if robust_std > 1e-12 else 0.0
        else:
            psr = _compute_psr(score_win, peak_idx, guard_bins)
    else:
        psr = _compute_psr(score_win, peak_idx, guard_bins)

    shift_sec = float(peak_lag) / rate_hz
    return round(shift_sec, 4), float(psr)


def _rms_envelope(
    samples: np.ndarray,
    sample_rate: int,
    hop_ms: int = 10,
) -> tuple[np.ndarray, float]:
    hop = max(1, round(sample_rate * hop_ms / 1000.0))
    n_frames = samples.size // hop
    if n_frames < 8:
        return np.zeros(0, dtype=np.float32), 1000.0 / hop_ms
    trimmed = samples[: n_frames * hop].reshape(n_frames, hop)
    env = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12).astype(np.float32)
    return env, sample_rate / hop


def _binary_vad_envelope(
    samples: np.ndarray,
    sample_rate: int,
    hop_ms: int = 20,
) -> tuple[np.ndarray, float]:
    """Compute binary speech-activity envelope for turn-taking anti-correlation."""
    rms, rate = _rms_envelope(samples, sample_rate, hop_ms=hop_ms)
    if rms.size < 20:
        return np.zeros(0, dtype=np.float32), rate
    db = np.clip(20.0 * np.log10(rms + 1e-8), -80.0, 0.0)
    p_low = float(np.percentile(db, 20))
    p_high = float(np.percentile(db, 85))
    if p_high - p_low < 4.0:
        return np.zeros(0, dtype=np.float32), rate
    thr = max(p_low + 6.0, float(np.percentile(db, 65)) - 6.0)
    vad = (db > thr).astype(np.float32)
    return vad, rate


def estimate_track_shift(
    ref_samples: np.ndarray,
    target_samples: np.ndarray,
    *,
    sample_rate: int = _WAVEFORM_SR,
    max_offset_sec: float = 30.0,
    ref_vad_samples: np.ndarray | None = None,
    target_vad_samples: np.ndarray | None = None,
    vad_sample_rate: int = _VAD_SR,
) -> tuple[float, float, str, float | None]:
    """Estimate (shift_sec, confidence, method, drift_ms_per_min) to align target onto ref.

    Tier 1: Waveform / RMS envelope positive cross-correlation (sync claps or mic bleed).
    Tier 2: VAD turn-taking anti-correlation (remote headphone dual-host recordings with no bleed).
    """
    ref_bp = _bandpass_speech(ref_samples, sample_rate)
    tgt_bp = _bandpass_speech(target_samples, sample_rate)

    wf_shift, wf_psr = _correlate_with_lag_limit(
        ref_bp,
        tgt_bp,
        rate_hz=float(sample_rate),
        max_offset_sec=max_offset_sec,
        mode="abs_max",
    )

    ref_env, env_rate = _rms_envelope(ref_bp, sample_rate, hop_ms=10)
    tgt_env, _ = _rms_envelope(tgt_bp, sample_rate, hop_ms=10)
    env_shift, env_psr = _correlate_with_lag_limit(
        ref_env,
        tgt_env,
        rate_hz=env_rate,
        max_offset_sec=max_offset_sec,
        mode="pos_max",
    )

    # Extreme-value noise floor for long waveform xcorr grows with sqrt(2*ln(N));
    # require strict PSR (>= 16) OR corroboration with envelope positive correlation.
    wf_corroborated = env_psr >= 5.0 and abs(wf_shift - env_shift) <= 0.15
    if wf_psr >= 16.0 or (wf_psr >= 10.0 and wf_corroborated):
        conf = round(float(min(1.0, max(0.0, (wf_psr - 8.0) / 14.0))), 4)
        drift = _estimate_waveform_drift(ref_bp, tgt_bp, sample_rate=sample_rate, base_shift=wf_shift)
        return wf_shift, conf, "waveform_xcorr", drift

    if env_psr >= 8.5:
        conf = round(float(min(1.0, max(0.0, (env_psr - 4.5) / 8.0))), 4)
        return env_shift, conf, "envelope_xcorr", None

    # Tier 2: Remote headphone dual-host recording -> VAD turn-taking anti-correlation
    vad_src_ref = ref_vad_samples if ref_vad_samples is not None else ref_samples
    vad_src_tgt = target_vad_samples if target_vad_samples is not None else target_samples
    vad_sr = vad_sample_rate if ref_vad_samples is not None else sample_rate

    v1, v_rate = _binary_vad_envelope(vad_src_ref, vad_sr, hop_ms=20)
    v2, _ = _binary_vad_envelope(vad_src_tgt, vad_sr, hop_ms=20)
    if v1.size >= 100 and v2.size >= 100:
        vad_baseline_sec = max(max_offset_sec * 3.0, 90.0)
        turn_shift, turn_z = _correlate_with_lag_limit(
            v1,
            v2,
            rate_hz=v_rate,
            max_offset_sec=max_offset_sec,
            mode="neg_min",
            baseline_sec=vad_baseline_sec,
        )
        drift_vad: float | None = None
        consistency_bonus = 0.0
        min_v = min(v1.size, v2.size)
        dur_sec = min_v / v_rate
        if dur_sec >= 300.0:
            half = min_v // 2
            s1, z1 = _correlate_with_lag_limit(
                v1[:half],
                v2[:half],
                rate_hz=v_rate,
                max_offset_sec=max_offset_sec,
                mode="neg_min",
                baseline_sec=vad_baseline_sec,
            )
            s2, z2 = _correlate_with_lag_limit(
                v1[half : 2 * half],
                v2[half : 2 * half],
                rate_hz=v_rate,
                max_offset_sec=max_offset_sec,
                mode="neg_min",
                baseline_sec=vad_baseline_sec,
            )
            if z1 >= 3.5 and z2 >= 3.5:
                span_min = (half / v_rate) / 60.0
                drift_vad = round(((s2 - s1) * 1000.0) / max(span_min, 0.1), 2)
                if abs(s2 - s1) <= 1.5:
                    consistency_bonus = 0.20

        if turn_z >= 4.0:
            base_conf = min(0.75, 0.40 + (turn_z - 4.0) * 0.15)
            conf = round(min(0.95, base_conf + consistency_bonus), 4)
            # If waveform correlation peak corroborates the VAD turn-taking window, refine to sub-ms!
            if wf_psr >= 8.0 and abs(wf_shift - turn_shift) <= 1.0:
                return wf_shift, round(min(0.98, conf + 0.08), 4), "vad_plus_waveform", drift_vad
            return turn_shift, conf, "vad_turn_taking", drift_vad

    # Neither acoustic bleed nor conversational turn-taking produced a reliable lock
    fallback_conf = round(float(min(0.35, max(0.0, (wf_psr - 8.0) / 30.0))), 4)
    return wf_shift, fallback_conf, "low_confidence_fallback", None


def _estimate_waveform_drift(
    ref_bp: np.ndarray,
    tgt_bp: np.ndarray,
    *,
    sample_rate: int,
    base_shift: float,
) -> float | None:
    min_len = min(ref_bp.size, tgt_bp.size)
    duration_sec = min_len / sample_rate
    if duration_sec < 60.0:
        return None
    seg_len = min_len // 3
    search_cap = min(30.0, abs(base_shift) + 3.0)
    h_shift, h_psr = _correlate_with_lag_limit(
        ref_bp[:seg_len], tgt_bp[:seg_len], rate_hz=float(sample_rate), max_offset_sec=search_cap
    )
    t_shift, t_psr = _correlate_with_lag_limit(
        ref_bp[-seg_len:], tgt_bp[-seg_len:], rate_hz=float(sample_rate), max_offset_sec=search_cap
    )
    if h_psr < 12.0 or t_psr < 12.0:
        return None
    span_min = (2.0 * seg_len / sample_rate) / 60.0
    if span_min <= 0:
        return None
    return round(((t_shift - h_shift) * 1000.0) / span_min, 2)


def _apply_shift_ffmpeg(
    source_path: Path,
    output_path: Path,
    *,
    shift_sec: float,
    target_duration_sec: float | None,
    ffmpeg_bin: str,
) -> None:
    """Apply positive delay or negative trim via FFmpeg without modifying source_path."""
    filters: list[str] = []
    if shift_sec > 0.0005:
        delay_ms = round(shift_sec * 1000.0)
        filters.append(f"adelay={delay_ms}:all=1")
    elif shift_sec < -0.0005:
        trim_start = abs(shift_sec)
        filters.append(f"atrim=start={trim_start:.4f},asetpts=PTS-STARTPTS")

    if target_duration_sec is not None and target_duration_sec > 0:
        filters.append(f"apad=whole_dur={target_duration_sec:.4f}")
        filters.append(f"atrim=duration={target_duration_sec:.4f}")

    cmd = [ffmpeg_bin, "-nostdin", "-y", "-v", "error", "-i", str(source_path)]
    if filters:
        cmd.extend(["-af", ",".join(filters)])
    cmd.extend(["-c:a", "pcm_s16le", str(output_path)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg alignment failed for '{source_path.name}': {proc.stderr.strip()}")


def _render_preview_mix(aligned_paths: list[Path], output_path: Path, *, ffmpeg_bin: str) -> None:
    cmd = [ffmpeg_bin, "-nostdin", "-y", "-v", "error"]
    for p in aligned_paths:
        cmd.extend(["-i", str(p)])
    cmd.extend(
        [
            "-filter_complex",
            f"amix=inputs={len(aligned_paths)}:duration=longest:normalize=1",
            "-c:a",
            "pcm_s16le",
            str(output_path),
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg preview mix failed: {proc.stderr.strip()}")


class AlignTracksTool(BaseTool):
    """Align multiple independent podcast tracks onto a shared timeline."""

    name = "align_tracks"
    description = (
        "Estimate time offsets between multi-track audio files (supporting both acoustic bleed / "
        "sync claps via cross-correlation and remote headphone recordings via VAD turn-taking "
        "anti-correlation), check confidence and drift, and write aligned WAV tracks into the "
        "episode workspace without altering original files."
    )
    args_schema = AlignTracksArgs

    def execute(self, args: AlignTracksArgs, ctx: ToolContext) -> ToolResult:  # type: ignore[override]
        if args.paths:
            targets = [(Path(p).expanduser().resolve(), Path(p).stem) for p in args.paths]
        else:
            targets = [
                (Path(t.original_path).resolve(), t.speaker_hint)
                for t in ctx.workspace.manifest.tracks
            ]

        if len(targets) < 2:
            return ToolResult(
                ok=False,
                summary="align_tracks requires at least 2 audio tracks.",
                error=f"Received {len(targets)} track(s); single-track audio should skip alignment.",
            )

        if args.reference_index >= len(targets):
            return ToolResult(
                ok=False,
                summary=f"reference_index {args.reference_index} is out of range for {len(targets)} tracks.",
                error="Invalid reference_index.",
            )

        ref_path, ref_speaker = targets[args.reference_index]
        ref_wf = _decode_mono_float32(
            ref_path,
            ffmpeg_bin=ctx.settings.ffmpeg_bin,
            sample_rate=_WAVEFORM_SR,
            max_seconds=_MAX_WAVEFORM_SEC,
        )
        ref_vad = _decode_mono_float32(
            ref_path,
            ffmpeg_bin=ctx.settings.ffmpeg_bin,
            sample_rate=_VAD_SR,
            max_seconds=None,
        )
        manual_map = args.manual_offsets or {}

        estimates: list[dict[str, Any]] = []
        max_aligned_duration = 0.0
        for idx, (path, speaker) in enumerate(targets):
            probe = probe_audio_file(
                path,
                ffprobe_bin=ctx.settings.ffprobe_bin,
                ffmpeg_bin=ctx.settings.ffmpeg_bin,
                speaker_hint=speaker,
            )
            if idx == args.reference_index:
                shift_sec, conf, method, drift = 0.0, 1.0, "reference", None
            elif str(path) in manual_map or path.name in manual_map:
                shift_sec = float(manual_map.get(str(path), manual_map[path.name]))
                conf, method, drift = 1.0, "manual_override", None
            else:
                tgt_wf = _decode_mono_float32(
                    path,
                    ffmpeg_bin=ctx.settings.ffmpeg_bin,
                    sample_rate=_WAVEFORM_SR,
                    max_seconds=_MAX_WAVEFORM_SEC,
                )
                tgt_vad = _decode_mono_float32(
                    path,
                    ffmpeg_bin=ctx.settings.ffmpeg_bin,
                    sample_rate=_VAD_SR,
                    max_seconds=None,
                )
                shift_sec, conf, method, drift = estimate_track_shift(
                    ref_wf,
                    tgt_wf,
                    sample_rate=_WAVEFORM_SR,
                    max_offset_sec=args.max_offset_sec,
                    ref_vad_samples=ref_vad,
                    target_vad_samples=tgt_vad,
                    vad_sample_rate=_VAD_SR,
                )

            insane_drift = drift is not None and abs(drift) > _MAX_SANE_DRIFT_MS_PER_MIN
            low_conf = (conf < _CONFIDENCE_THRESHOLD) or insane_drift
            effective_dur = max(0.1, probe.duration_sec + shift_sec)
            max_aligned_duration = max(max_aligned_duration, effective_dur)
            estimates.append(
                {
                    "idx": idx,
                    "path": path,
                    "speaker": speaker,
                    "shift_sec": shift_sec,
                    "confidence": conf,
                    "method": method,
                    "drift_ms_per_min": drift,
                    "low_confidence": low_conf,
                }
            )

        aligned_results: list[TrackAlignmentResult] = []
        artifacts: dict[str, str] = {}
        aligned_paths: list[Path] = []
        low_conf_tracks: list[str] = []

        for item in estimates:
            src: Path = item["path"]
            out_path = ctx.workspace.artifact_path(f"aligned/{src.stem}_aligned.wav")
            _apply_shift_ffmpeg(
                src,
                out_path,
                shift_sec=item["shift_sec"],
                target_duration_sec=max_aligned_duration,
                ffmpeg_bin=ctx.settings.ffmpeg_bin,
            )
            art_key = f"aligned_{src.stem}"
            ctx.workspace.register_artifact(art_key, out_path)
            artifacts[art_key] = str(out_path)
            aligned_paths.append(out_path)
            if item["low_confidence"]:
                low_conf_tracks.append(src.name)

            aligned_results.append(
                TrackAlignmentResult(
                    source_path=str(src),
                    aligned_path=str(out_path),
                    speaker_hint=item["speaker"],
                    is_reference=(item["idx"] == args.reference_index),
                    shift_sec=item["shift_sec"],
                    confidence=item["confidence"],
                    method=item["method"],
                    low_confidence=item["low_confidence"],
                    drift_ms_per_min=item["drift_ms_per_min"],
                )
            )

        preview_mix_path: str | None = None
        if args.create_preview_mix:
            mix_file = ctx.workspace.artifact_path("aligned/aligned_preview_mix.wav")
            _render_preview_mix(aligned_paths, mix_file, ffmpeg_bin=ctx.settings.ffmpeg_bin)
            ctx.workspace.register_artifact("aligned_preview_mix", mix_file)
            artifacts["aligned_preview_mix"] = str(mix_file)
            preview_mix_path = str(mix_file)

        report = {
            "reference_track": str(ref_path),
            "reference_speaker": ref_speaker,
            "aligned_duration_sec": round(max_aligned_duration, 3),
            "has_low_confidence": bool(low_conf_tracks),
            "low_confidence_tracks": low_conf_tracks,
            "preview_mix_path": preview_mix_path,
            "tracks": [r.model_dump() for r in aligned_results],
        }
        report_path = ctx.workspace.artifact_path("align_report.json")
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        ctx.workspace.register_artifact("align_report", report_path)
        artifacts["align_report"] = str(report_path)

        shifts_summary = ", ".join(
            f"{Path(r.source_path).name}: {r.shift_sec:+.3f}s ({r.method}, conf={r.confidence:.2f})"
            for r in aligned_results
            if not r.is_reference
        )
        summary = f"Aligned {len(aligned_results)} tracks against {ref_path.name} ({shifts_summary})."
        if low_conf_tracks:
            summary += f" WARNING: low alignment confidence for {', '.join(low_conf_tracks)}."

        return ToolResult(
            ok=True,
            summary=summary,
            data=report,
            artifacts=artifacts,
        )
