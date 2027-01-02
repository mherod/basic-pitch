"""Write a small SoundFont 2.01 bank from mono samples held in memory."""

from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

# Generators from the SoundFont 2.01 specification, section 8.1.3.
PAN, ATTACK, RELEASE, SCALE_TUNING, EXCLUSIVE_CLASS = 17, 34, 38, 56, 57
_INSTRUMENT, _KEYS, _VELOCITIES, _SAMPLE, _LOOPS, _ATTENUATION = 41, 43, 44, 53, 54, 48


@dataclass(frozen=True)
class Zone:
    """One sample, and the keys and velocities that play it.

    ``loop`` gives the first and last frame of a sustained loop. ``fader`` names the
    MIDI controller that sets this zone's level, on the same curve as channel volume.
    """

    samples: np.ndarray
    rate: int
    root: int
    keys: Tuple[int, int]
    velocities: Tuple[int, int] = (1, 127)
    loop: Tuple[int, int] = (0, 0)
    fader: int = 0
    generators: Dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Preset:
    name: str
    bank: int
    program: int
    zones: Sequence[Zone]


def remaining_generators(presets: Sequence[Preset]) -> int:
    """Count free slots in the bank's instrument generator table.

    The last instrument bag holds a 16-bit end index. Every zone needs key range,
    velocity range, loop mode and sample ID in addition to its custom generators.
    """
    return 65535 - sum(4 + len(zone.generators) for preset in presets for zone in preset.zones)


def _chunk(name: bytes, data: bytes) -> bytes:
    if len(data) % 2:
        data += b"\0"
    return struct.pack("<4sI", name, len(data)) + data


def _name(text: str) -> bytes:
    return text.encode("ascii", "replace")[:19]


def timecents(seconds: float) -> int:
    return round(1200 * float(np.log2(seconds)))


def place_layers(counts: Mapping[int, int]) -> Dict[int, List[Tuple[int, Tuple[int, int]]]]:
    """Give each recorded layer of a key a trigger of its own, as a sampler key and a velocity range.

    A key has 127 velocities, so it cannot tell more layers apart. The rest move to keys that nothing
    uses. Write such a zone with the sampler key as its ``root`` and in ``keys``. It then sounds at its
    recorded pitch, and a General MIDI version of the part keeps the real key. List the layers of a key
    from soft to loud. Each sampler key gets some of every loudness.
    """
    spare = [key for key in range(128) if key not in counts]
    needed = {key: max(0, count - 1) // 127 for key, count in counts.items()}
    if sum(needed.values()) > len(spare):
        raise ValueError("Too many layers for the keys that are free")
    placed: Dict[int, List[Tuple[int, Tuple[int, int]]]] = {}
    for key in sorted(counts):
        count = counts[key]
        keys = [key]
        del needed[key]
        if count > 127:
            # About 70 layers to a key leave each a little room. Keep enough keys for the parts that follow.
            extra = min((count + 69) // 70 - 1, len(spare) - sum(needed.values()))
            keys += [spare.pop() for _ in range(extra)]
        placed[key] = []
        for layer in range(count):
            lane, step = layer % len(keys), layer // len(keys)
            size = (count - lane + len(keys) - 1) // len(keys)
            placed[key].append((keys[lane], (1 + 127 * step // size, 127 * (step + 1) // size)))
    return placed


def write_soundfont(path: Path, title: str, presets: Sequence[Preset]) -> None:
    """Keep each zone's own level and tuning. Presets are sorted by bank and program, as players expect."""
    if remaining_generators(presets) < 0:
        raise ValueError("Too many instrument generators for one SoundFont")
    pack = struct.pack
    presets = sorted(presets, key=lambda preset: (preset.bank, preset.program))
    samples = bytearray()
    phdr, pbag, pgen, inst, ibag, imod, igen, shdr = (bytearray() for _ in range(8))
    count = 0
    for index, preset in enumerate(presets):
        phdr += pack("<20sHHHIII", _name(preset.name), preset.program, preset.bank, index, 0, 0, 0)
        pbag += pack("<HH", index, 0)
        pgen += pack("<HH", _INSTRUMENT, index)
        inst += pack("<20sH", _name(preset.name), len(ibag) // 4)
        for zone in preset.zones:
            pcm = np.rint(np.clip(zone.samples, -1, 1) * 32767).astype("<i2")
            if pcm.ndim != 1 or len(pcm) < 48 or not 0 <= zone.root <= 127:
                raise ValueError(f"Invalid sample for {preset.name}")
            ibag += pack("<HH", len(igen) // 4, len(imod) // 10)
            if zone.fader:
                # Concave, unipolar and negative, like the standard volume controllers.
                imod += pack("<HHhHH", 0x0580 | zone.fader, _ATTENUATION, 960, 0, 0)
            igen += pack("<HBBHBB", _KEYS, *zone.keys, _VELOCITIES, *zone.velocities)
            for generator, amount in sorted(zone.generators.items()):
                igen += pack("<Hh", generator, amount)
            looped = zone.loop[1] > zone.loop[0]
            igen += pack("<HHHH", _LOOPS, int(looped), _SAMPLE, count)
            start = len(samples) // 2
            first, last = zone.loop if looped else (8, len(pcm) - 8)
            shdr += pack(
                "<20sIIIIIBbHH",
                _name(f"{preset.name[:12]} {count}"),
                start,
                start + len(pcm),
                start + first,
                start + last,
                zone.rate,
                zone.root,
                0,
                0,
                1,
            )
            samples += pcm.tobytes() + bytes(46 * 2)  # The specification requires 46 silent samples.
            count += 1
    # The terminal record in each table gives the end index of the preceding record.
    phdr += pack("<20sHHHIII", b"EOP", 0, 0, len(presets), 0, 0, 0)
    pbag += pack("<HH", len(presets), 0)
    inst += pack("<20sH", b"EOI", len(ibag) // 4)
    ibag += pack("<HH", len(igen) // 4, len(imod) // 10)
    tables: List[Tuple[bytes, bytes]] = [
        (b"phdr", bytes(phdr)),
        (b"pbag", bytes(pbag)),
        (b"pmod", bytes(10)),
        (b"pgen", bytes(pgen) + bytes(4)),
        (b"inst", bytes(inst)),
        (b"ibag", bytes(ibag)),
        (b"imod", bytes(imod) + bytes(10)),
        (b"igen", bytes(igen) + bytes(4)),
        (b"shdr", bytes(shdr) + b"EOS" + bytes(43)),
    ]
    info = _chunk(b"ifil", pack("<HH", 2, 1)) + _chunk(b"isng", b"EMU8000\0") + _chunk(b"INAM", _name(title) + b"\0")
    path.write_bytes(
        _chunk(
            b"RIFF",
            b"sfbk"
            + _chunk(b"LIST", b"INFO" + info)
            + _chunk(b"LIST", b"sdta" + _chunk(b"smpl", bytes(samples)))
            + _chunk(b"LIST", b"pdta" + b"".join(_chunk(name, data) for name, data in tables)),
        )
    )
