# SPDX-License-Identifier: GPL-3.0-only
"""Makes the zip to download: python package.py [BUILD_FOLDER] -> BUILD_FOLDER/bolt-windows-x64.zip

The program, the stimulus for the loudness, the guide and the license of everything that is compiled in."""

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NEURAL_AUDIO = "deps/cpugrad/deps/NeuralAudio"
LICENSES = {
    "neural-amp-modeler": "resources/LICENSE.neural-amp-modeler",
    "cpugrad": "deps/cpugrad/LICENSE",
    "cpugrad-others": "deps/cpugrad/LICENSES",
    "NeuralAudio": f"{NEURAL_AUDIO}/LICENSE",
    "NeuralAudio-others": f"{NEURAL_AUDIO}/LICENSES",
    "AudioDsp": f"{NEURAL_AUDIO}/deps/AudioDsp/LICENSE",
    "pffft": f"{NEURAL_AUDIO}/deps/AudioDsp/deps/pffft/LICENSE.txt",
    "eigen": f"{NEURAL_AUDIO}/deps/eigen/COPYING.MPL2",
    "json": f"{NEURAL_AUDIO}/deps/json/LICENSE.MIT",
    "math_approx": f"{NEURAL_AUDIO}/deps/math_approx/LICENSE",
    "NeuralAmpModelerCore": f"{NEURAL_AUDIO}/deps/NeuralAmpModelerCore/LICENSE",
    "RTNeural": f"{NEURAL_AUDIO}/deps/RTNeural/LICENSE",
    "xsimd": f"{NEURAL_AUDIO}/deps/RTNeural/modules/xsimd/LICENSE",
}


def main() -> None:
    build = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build"
    files = {"bolt.exe": build / "bolt.exe", "loudness_input.wav": ROOT / "resources/loudness_input.wav",
             "LICENSE.txt": ROOT / "LICENSE", "THIRD_PARTY.md": ROOT / "THIRD_PARTY.md", "README.md": ROOT / "README.md",
             "docs/job.md": ROOT / "docs/job.md"}
    files |= {f"licenses/{name}.txt": ROOT / path for name, path in LICENSES.items()}
    files |= {f"docs/images/{p.name}": p for p in sorted((ROOT / "docs/images").glob("*.gif"))}
    target = build / "bolt-windows-x64.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as out:
        for name, path in files.items():
            out.write(path, f"bolt/{name}")
    print(f"{target}: {len(files)} files, {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
