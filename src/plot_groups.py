"""Read geometric component labels without changing the legacy stroke matcher inputs."""
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import json

from component_axes import COMPONENTS as AXIS_COMPONENTS, features as axis_features
from falling_geometry import FALL_COMPONENTS
from upward_hooks import HOOK_TYPES

SOURCE = Path(__file__).resolve().parent
KVG = '{http://kanjivg.tagaini.net}'
FEATURES = FALL_COMPONENTS | AXIS_COMPONENTS | {'宀', '亠', '冖', '囗', '天', '木', '見', '匕', '礻', '衤', '灬', '令'}


def read_groups(archive, commit, character, commands):
    filename = f'kanjivg-{commit}/kanji/{ord(character):05x}.svg'
    try:
        content = archive.read(filename)
    except KeyError:
        return []
    root = ET.fromstring(content)
    paths = root.findall('.//{*}path')
    if [p.get('d') for p in paths] != commands:
        # A caller supplying a different stroke sequence can pass its own groups.
        return []
    indices = {path: i for i, path in enumerate(paths)}
    groups = []
    split = {}
    dots = set()
    for node in root.iter():
        name = node.get(KVG + 'element')
        if name not in FEATURES:
            continue
        ids = [indices[p] for p in node.findall('.//{*}path')]
        if name == '灬':
            if len(ids) == 4 and all(paths[i].get(KVG+'type', '').startswith('㇔') for i in ids):
                dots.update(ids)
            continue
        part = node.get(KVG + 'part')
        if name in ('宀', '亠', '冖', '囗') and part:
            split.setdefault((name, node.get(KVG+'number')), []).append((int(part), ids))
        elif ids:
            groups.append((name, ids))
    types = [path.get(KVG + 'type', '') for path in paths]
    if dots:
        # All components in one glyph share a marker radius (e.g. 鷦 and 驫).
        groups.append(('four-dots', sorted(dots)))
    diagonal = [i for i, kind in enumerate(types) if i not in dots and kind
                and all(k.rstrip('abc') in ('㇒', '㇓', '㇏', '㇔', '㇀') for k in kind.split('/'))]
    if diagonal:
        groups.append(('diagonal', diagonal))
    groups.extend(axis_features(groups, types))
    falls = [i for i, kind in enumerate(types) if "㇏" in kind or "㇔" in kind]
    if falls:
        groups.append(("falling-ends", falls))
    hooks = [i for i, kind in enumerate(types) if kind.startswith(HOOK_TYPES)]
    if hooks:
        groups.append(('upward-hook', hooks))
    for (name, _), chunks in split.items():
        if sorted(n for n, _ in chunks) == list(range(1, len(chunks)+1)):
            groups.append((name, [i for _, group in sorted(chunks) for i in group]))
    return groups


def load_groups(characters, commands):
    commit = json.loads((SOURCE/'grade1-source.json').read_text('utf8'))['commit']
    with ZipFile(SOURCE.parent/'sources/kanjivg.zip') as archive:
        return {c: read_groups(archive, commit, c, commands[c]) for c in characters}
