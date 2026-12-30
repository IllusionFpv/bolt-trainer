# SPDX-FileCopyrightText: 2026 IllusionFpv
# SPDX-License-Identifier: GPL-3.0-only
"""Makes the zip to download: python package.py [BUILD_FOLDER] -> BUILD_FOLDER/bolt-windows-x64.zip (Linux: bolt-linux-x64.zip, macOS: bolt-macos-arm64.zip)

The program, the stimulus for the loudness, the guide and the license of everything that is compiled in. On macOS also the Vulkan loader and
the two drivers (core/mac_driver.h), from the Vulkan SDK in VULKAN_SDK."""

import json
import os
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


MAC_DRIVERS = ("kosmickrisp", "moltenvk")


def mac_vulkan(build: Path) -> dict:
    """The loader, the two drivers with a manifest that finds them next to it, and their licenses."""
    if not os.environ.get("VULKAN_SDK"):
        raise SystemExit("VULKAN_SDK: the Vulkan SDK is needed, with MoltenVK and KosmicKrisp")
    sdk = Path(os.environ["VULKAN_SDK"])
    files = {"vulkan/libvulkan.1.dylib": (sdk / "lib/libvulkan.1.dylib").resolve()}
    files |= {f"licenses/macos/{p.name}": p for p in sorted((ROOT / "resources/licenses-macos").glob("*.txt"))}
    for driver in MAC_DRIVERS:
        found = [p for p in sorted((sdk / "share/vulkan/icd.d").glob("*.json")) if driver in p.name.lower()]
        if not found:
            raise SystemExit(f"{driver}: not in the Vulkan SDK")
        manifest = json.loads(found[0].read_text("utf-8"))
        library = (found[0].parent / manifest["ICD"]["library_path"]).resolve()
        manifest["ICD"]["library_path"] = f"./{library.name}"
        made = build / f"{driver}.json"
        made.write_text(json.dumps(manifest, indent=4) + "\n", "utf-8")
        files |= {f"vulkan/{library.name}": library, f"vulkan/{made.name}": made}
    return files


def main() -> None:
    build = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build"
    system, program = {"win32": ("windows-x64", "bolt.exe"), "darwin": ("macos-arm64", "bolt")}.get(sys.platform, ("linux-x64", "bolt"))
    files = {program: build / program, "loudness_input.wav": ROOT / "resources/loudness_input.wav",
             "sound_best.wav": ROOT / "resources/sound_best.wav", "sound_finished.wav": ROOT / "resources/sound_finished.wav",
             "sound_riff.wav": ROOT / "resources/sound_riff.wav",
             "LICENSE.txt": ROOT / "LICENSE", "THIRD_PARTY.md": ROOT / "THIRD_PARTY.md", "README.md": ROOT / "README.md",
             "docs/job.md": ROOT / "docs/job.md"}
    for name, path in LICENSES.items():
        if (ROOT / path).is_dir():
            inside = {f"licenses/{name}/{p.relative_to(ROOT / path).as_posix()}": p for p in sorted((ROOT / path).rglob("*")) if p.is_file()}
            if not inside:
                raise SystemExit(f"{path}: no licenses inside")
            files |= inside
        else:
            files[f"licenses/{name}.txt"] = ROOT / path
    files |= {f"docs/images/{p.name}": p for p in sorted((ROOT / "docs/images").glob("*.gif"))}
    if sys.platform == "darwin":
        files |= mac_vulkan(build)
    target = build / f"bolt-{system}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as out:
        for name, path in files.items():
            entry = zipfile.ZipInfo.from_file(path, f"bolt/{name}")
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = (0o100755 if name == program else 0o100644) << 16    # unzip keeps the program executable
            out.writestr(entry, path.read_bytes())
    print(f"{target}: {len(files)} files, {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
