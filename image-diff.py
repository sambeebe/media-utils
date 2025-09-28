#!/usr/bin/env python3
"""
Generalized image sequence diff program combining statistical and perceptual metrics.
Supports single images and image sequences with multiple output formats.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

try:
    import OpenImageIO as oiio
    HAS_OIIO = True
except ImportError:
    HAS_OIIO = False

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


class ImageDiffMetrics:
    """Container for image difference metrics."""

    def __init__(self):
        self.max_error: Optional[float] = None
        self.mean_error: Optional[float] = None
        self.rms_error: Optional[float] = None
        self.std_error: Optional[float] = None
        self.ssim_value: Optional[float] = None
        self.ssim_db: Optional[float] = None
        self.psnr_value: Optional[float] = None
        self.mse: Optional[float] = None
        self.per_channel: Optional[Dict[str, Dict[str, float]]] = None


class ImageDiffTool:
    """Main class for image comparison operations."""

    def __init__(self, use_ffmpeg: bool = True, use_oiio: bool = True):
        self.use_ffmpeg = use_ffmpeg and self._check_ffmpeg()
        self.use_oiio = use_oiio and HAS_OIIO and HAS_NUMPY

        if not (self.use_ffmpeg or self.use_oiio):
            raise RuntimeError("No available backends. Install OpenImageIO+numpy or ensure ffmpeg is available.")

    def _check_ffmpeg(self) -> bool:
        """Check if ffmpeg is available."""
        try:
            subprocess.run(["ffmpeg", "-version"],
                         stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL,
                         check=True)
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False

    def _load_image_oiio(self, path: str) -> Optional[np.ndarray]:
        """Load image using OpenImageIO."""
        if not self.use_oiio:
            return None

        try:
            img = oiio.ImageInput.open(path)
            if not img:
                raise RuntimeError(f"Could not open {path}: {oiio.geterror()}")

            spec = img.spec()
            pixels = img.read_image("float")
            img.close()

            return np.array(pixels).reshape(spec.height, spec.width, spec.nchannels)
        except Exception as e:
            print(f"Warning: Could not load {path} with OpenImageIO: {e}")
            return None

    def _compute_statistical_metrics(self, img1: np.ndarray, img2: np.ndarray) -> ImageDiffMetrics:
        """Compute statistical difference metrics using numpy."""
        metrics = ImageDiffMetrics()

        diff = np.abs(img1 - img2)
        squared_diff = (img1 - img2) ** 2

        metrics.max_error = float(diff.max())
        metrics.mean_error = float(diff.mean())
        metrics.rms_error = float(np.sqrt(squared_diff.mean()))
        metrics.std_error = float(diff.std())
        metrics.mse = float(squared_diff.mean())

        # Per-channel analysis
        if len(img1.shape) == 3 and img1.shape[2] > 1:
            channel_names = ['R', 'G', 'B', 'A'][:img1.shape[2]]
            metrics.per_channel = {}

            for i, name in enumerate(channel_names):
                ch_diff = np.abs(img1[:, :, i] - img2[:, :, i])
                ch_squared_diff = (img1[:, :, i] - img2[:, :, i]) ** 2

                metrics.per_channel[name] = {
                    'max_error': float(ch_diff.max()),
                    'mean_error': float(ch_diff.mean()),
                    'rms_error': float(np.sqrt(ch_squared_diff.mean())),
                    'mse': float(ch_squared_diff.mean())
                }

        return metrics

    def _compute_ffmpeg_metrics(self, file1: str, file2: str) -> ImageDiffMetrics:
        """Compute SSIM and PSNR using ffmpeg."""
        metrics = ImageDiffMetrics()

        if not self.use_ffmpeg:
            return metrics

        cmd = [
            "ffmpeg",
            "-i", file1,
            "-i", file2,
            "-lavfi", "[0:v][1:v]ssim;[0:v][1:v]psnr",
            "-f", "null", "-"
        ]

        try:
            proc = subprocess.run(cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

            # Parse SSIM
            ssim_match = re.search(r"All:([\d\.]+) \(([\d\.]+)\)", proc.stderr)
            if ssim_match:
                metrics.ssim_value = float(ssim_match.group(1))
                metrics.ssim_db = float(ssim_match.group(2))

            # Parse PSNR
            psnr_match = re.search(r"average:([\d\.]+)", proc.stderr)
            if psnr_match:
                metrics.psnr_value = float(psnr_match.group(1))

        except subprocess.CalledProcessError as e:
            print(f"Warning: FFmpeg failed: {e}")

        return metrics

    def compare_images(self, file1: str, file2: str) -> ImageDiffMetrics:
        """Compare two images and return comprehensive metrics."""
        # Start with ffmpeg metrics
        metrics = self._compute_ffmpeg_metrics(file1, file2)

        # Add statistical metrics if OpenImageIO is available
        if self.use_oiio:
            img1 = self._load_image_oiio(file1)
            img2 = self._load_image_oiio(file2)

            if img1 is not None and img2 is not None:
                if img1.shape != img2.shape:
                    print(f"Warning: Image dimensions differ: {img1.shape} vs {img2.shape}")
                    return metrics

                stat_metrics = self._compute_statistical_metrics(img1, img2)

                # Merge statistical metrics
                metrics.max_error = stat_metrics.max_error
                metrics.mean_error = stat_metrics.mean_error
                metrics.rms_error = stat_metrics.rms_error
                metrics.std_error = stat_metrics.std_error
                metrics.mse = stat_metrics.mse
                metrics.per_channel = stat_metrics.per_channel

        return metrics

    def compare_sequences(self, seq1_pattern: str, seq2_pattern: str) -> List[Tuple[str, str, ImageDiffMetrics]]:
        """Compare image sequences based on file patterns."""
        # Find matching files
        seq1_files = sorted(Path(".").glob(seq1_pattern))
        seq2_files = sorted(Path(".").glob(seq2_pattern))

        if len(seq1_files) != len(seq2_files):
            print(f"Warning: Sequence lengths differ: {len(seq1_files)} vs {len(seq2_files)}")

        results = []
        for f1, f2 in zip(seq1_files, seq2_files):
            metrics = self.compare_images(str(f1), str(f2))
            results.append((str(f1), str(f2), metrics))

        return results


def format_metrics_human(metrics: ImageDiffMetrics) -> str:
    """Format metrics for human-readable output."""
    output = []

    # Perceptual metrics
    if metrics.ssim_value is not None:
        output.append(f"SSIM: {metrics.ssim_value:.6f} ({metrics.ssim_db:.2f} dB)")
    if metrics.psnr_value is not None:
        output.append(f"PSNR: {metrics.psnr_value:.2f} dB")

    # Statistical metrics
    if metrics.max_error is not None:
        output.append(f"Max Error: {metrics.max_error:.6f}")
    if metrics.mean_error is not None:
        output.append(f"Mean Error: {metrics.mean_error:.6f}")
    if metrics.rms_error is not None:
        output.append(f"RMS Error: {metrics.rms_error:.6f}")
    if metrics.std_error is not None:
        output.append(f"Std Error: {metrics.std_error:.6f}")
    if metrics.mse is not None:
        output.append(f"MSE: {metrics.mse:.6f}")

    # Per-channel metrics
    if metrics.per_channel:
        output.append("\nPer-channel metrics:")
        for channel, ch_metrics in metrics.per_channel.items():
            output.append(f"  {channel}: Max={ch_metrics['max_error']:.6f}, "
                         f"Mean={ch_metrics['mean_error']:.6f}, "
                         f"RMS={ch_metrics['rms_error']:.6f}")

    return "\n".join(output)


def format_metrics_json(metrics: ImageDiffMetrics) -> Dict:
    """Format metrics as JSON-serializable dictionary."""
    return {
        'ssim_value': metrics.ssim_value,
        'ssim_db': metrics.ssim_db,
        'psnr_value': metrics.psnr_value,
        'max_error': metrics.max_error,
        'mean_error': metrics.mean_error,
        'rms_error': metrics.rms_error,
        'std_error': metrics.std_error,
        'mse': metrics.mse,
        'per_channel': metrics.per_channel
    }


def main():
    parser = argparse.ArgumentParser(description="Compare images or image sequences with multiple metrics")
    parser.add_argument("input1", help="First image or sequence pattern (e.g., 'frame_*.exr')")
    parser.add_argument("input2", help="Second image or sequence pattern")
    parser.add_argument("--sequence", "-s", action="store_true",
                       help="Treat inputs as sequence patterns")
    parser.add_argument("--format", "-f", choices=["human", "json", "csv"],
                       default="human", help="Output format")
    parser.add_argument("--no-ffmpeg", action="store_true",
                       help="Disable FFmpeg-based metrics (SSIM, PSNR)")
    parser.add_argument("--no-oiio", action="store_true",
                       help="Disable OpenImageIO-based metrics")
    parser.add_argument("--output", "-o", help="Output file (default: stdout)")

    args = parser.parse_args()

    # Initialize tool
    try:
        tool = ImageDiffTool(use_ffmpeg=not args.no_ffmpeg, use_oiio=not args.no_oiio)
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    # Process inputs
    if args.sequence:
        results = tool.compare_sequences(args.input1, args.input2)

        if args.format == "json":
            output_data = []
            for f1, f2, metrics in results:
                output_data.append({
                    'file1': f1,
                    'file2': f2,
                    'metrics': format_metrics_json(metrics)
                })
            output_str = json.dumps(output_data, indent=2)

        elif args.format == "csv":
            import csv
            import io
            output = io.StringIO()
            writer = csv.writer(output)

            # Header
            header = ['file1', 'file2', 'ssim_value', 'ssim_db', 'psnr_value',
                     'max_error', 'mean_error', 'rms_error', 'std_error', 'mse']
            writer.writerow(header)

            # Data rows
            for f1, f2, metrics in results:
                row = [f1, f2, metrics.ssim_value, metrics.ssim_db, metrics.psnr_value,
                       metrics.max_error, metrics.mean_error, metrics.rms_error,
                       metrics.std_error, metrics.mse]
                writer.writerow(row)

            output_str = output.getvalue()

        else:  # human format
            output_lines = []
            for f1, f2, metrics in results:
                output_lines.append(f"\n=== {f1} vs {f2} ===")
                output_lines.append(format_metrics_human(metrics))
            output_str = "\n".join(output_lines)

    else:
        # Single image comparison
        metrics = tool.compare_images(args.input1, args.input2)

        if args.format == "json":
            output_str = json.dumps(format_metrics_json(metrics), indent=2)
        elif args.format == "csv":
            print("CSV format not supported for single image comparison", file=sys.stderr)
            sys.exit(1)
        else:
            output_str = format_metrics_human(metrics)

    # Output results
    if args.output:
        with open(args.output, 'w') as f:
            f.write(output_str)
    else:
        print(output_str)


if __name__ == "__main__":
    main()