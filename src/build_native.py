"""Build the optional local contour accelerator with a C++17 compiler."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory


SOURCES = Path(__file__).resolve().parents[1] / 'native'


def library_path():
    suffix = '.dll' if os.name == 'nt' else '.dylib' if sys.platform == 'darwin' else '.so'
    digest = hashlib.sha256()
    for source in (SOURCES / 'contour.cpp', SOURCES / 'CMakeLists.txt', Path(__file__)):
        digest.update(source.read_bytes())
    name = f'contour_v1-{sysconfig.get_platform()}-{digest.hexdigest()[:16]}{suffix}'
    return Path(__file__).resolve().parent / '_native' / name


def main():
    target = library_path()
    target.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        stage = Path(directory)
        if os.name == 'nt':
            with TemporaryDirectory() as build:
                subprocess.run(['cmake', '-S', SOURCES, '-B', build,
                                '-DCMAKE_BUILD_TYPE=Release'], check=True)
                subprocess.run(['cmake', '--build', build, '--config', 'Release'], check=True)
                subprocess.run(['cmake', '--install', build, '--config', 'Release',
                                '--prefix', stage], check=True)
            compiled = stage / 'contour_v1.dll'
        else:
            flag = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
            compiled = stage / target.name
            subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O3', '-ffp-contract=off',
                            '-fPIC', flag, SOURCES/'contour.cpp', '-o', compiled], check=True)
        os.replace(compiled, target)
    print(target)


if __name__ == '__main__':
    main()
