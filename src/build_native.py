"""Build the optional local contour accelerator with a C++17 compiler."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def library_path():
    suffix = '.dll' if os.name == 'nt' else '.dylib' if sys.platform == 'darwin' else '.so'
    return Path(__file__).resolve().parent / '_native' / ('contour_v1' + suffix)


def main():
    target = library_path()
    sources = Path(__file__).resolve().parents[1] / 'native'
    target.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        stage = Path(directory)
        if os.name == 'nt':
            build = stage / 'build'
            subprocess.run(['cmake', '-S', sources, '-B', build], check=True)
            subprocess.run(['cmake', '--build', build, '--config', 'Release'], check=True)
            subprocess.run(['cmake', '--install', build, '--config', 'Release', '--prefix', stage], check=True)
        else:
            flag = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
            subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O3', '-ffp-contract=off',
                            '-fPIC', flag, sources/'contour.cpp', '-o', stage/target.name], check=True)
        os.replace(stage/target.name, target)
    print(target)


if __name__ == '__main__':
    main()
