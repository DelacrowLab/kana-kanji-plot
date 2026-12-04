"""Read numbered strokes and the components used by the font matcher."""
from xml.etree import ElementTree as ET

SVG = '{http://www.w3.org/2000/svg}'
ELEMENT = '{http://kanjivg.tagaini.net}element'
COMPONENTS = {'口','日','目','田','罒','⻖','⻏','隹','鬯'}


def read_stroke_record(archive, commit, character, components):
    code = f'{ord(character):05x}'
    root = ET.fromstring(archive.read(f'kanjivg-{commit}/kanji/{code}.svg'))
    paths = list(root.iter(SVG + 'path'))
    if not paths or any(p.get('id') != f'kvg:{code}-s{i}' or not p.get('d')
                        for i, p in enumerate(paths, 1)):
        raise ValueError(f'Invalid KanjiVG stroke sequence for {character}')
    positions = {path: i for i, path in enumerate(paths)}
    groups = []
    for group in root.iter(SVG + 'g'):
        if group.get(ELEMENT) and (components is None or group.get(ELEMENT) in components):
            indices = [positions[p] for p in group.iter(SVG + 'path')]
            if indices:
                groups.append([group.get(ELEMENT), indices])
    return [p.attrib['d'] for p in paths], [p.get('{http://kanjivg.tagaini.net}type', '') for p in paths], groups


def read_character(archive, commit, character, components=COMPONENTS):
    commands, _, groups = read_stroke_record(archive, commit, character, components)
    return commands, groups
