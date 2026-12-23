#!/usr/bin/env python
"""
Generate the meson.build files in each of the Cherab namespace packages.
"""
from pathlib import Path

PACKAGE_TEMPLATE = """\
py_files = files({py_files})
pxd_files = files({pxd_files})
pyx_files = files({pyx_files})
data_files = files({data_files})

# Preserve source hierarchy in installed location.
install_subdir = fs.parent(files('meson.build'))

foreach pyx_file : pyx_files
    py.extension_module(
        fs.stem(pyx_file),
        pyx_file,
        dependencies: cython_dependencies,
        install: true,
        subdir: install_subdir,
        cython_args: cython_args,
    )
endforeach

py.install_sources(
    py_files + pxd_files + data_files,
    subdir: install_subdir,
)

{sub_dirs}
"""

DEMOS_TEMPLATE = """\
demo_files = files({demo_files})

install_subdir = fs.parent(files('meson.build'))
# Strip leading demos directory.
install_subdir = fs.relative_to(install_subdir, 'demos')
install_data(
    demo_files,
    install_dir: f'{{datadir}}/share/cherab/demos/core/@install_subdir@',
)

{sub_dirs}
"""

# Where the namespace packages and demos are.
PACKAGE_DIR = Path(__file__).parent.parent / "cherab"
DEMOS_DIR = Path(__file__).parent.parent / "demos"

# Files and directories to exclude from the builds.
EXCLUDE_DIRS = ["__pycache__"]
EXCLUDE_SUFFIXES = [".c", ".so", ".html"]
EXCLUDE_FILES = ["meson.build", ".gitignore"]


def filter_contents(directory):
    contents = []
    for path in directory.iterdir():
        if path.is_dir():
            if path.name in EXCLUDE_DIRS:
                continue
        elif path.is_file():
            if path.name in EXCLUDE_FILES:
                continue
            if path.suffix in EXCLUDE_SUFFIXES:
                continue
        contents.append(path)
    contents = sorted(contents)
    return contents

def write_package_build_file(path):
    contents = filter_contents(path)
    if not contents:  # No point having meson.build files in empty directories.
        return
    py_files = ', '.join(f"'{path.name}'" for path in contents if path.suffix == ".py")
    pxd_files = ', '.join(f"'{path.name}'" for path in contents if path.suffix == ".pxd")
    pyx_files = ', '.join(f"'{path.name}'" for path in contents if path.suffix == ".pyx")
    data_files = ', '.join(
        f"'{path.name}'" for path in contents
        if path.is_file() and not path.suffix in (".py", ".pxd", ".pyx")
    )
    sub_dirs = '\n'.join(f"subdir('{path.name}')" for path in contents if path.is_dir())
    build = path / "meson.build"
    text = PACKAGE_TEMPLATE.format(py_files=py_files, pxd_files=pxd_files,
                                   pyx_files=pyx_files, data_files=data_files,
                                   sub_dirs=sub_dirs)
    # Remove the double newline if sub_dirs is an empty list.
    text = text.removesuffix('\n\n')
    build.write_text(text)
    for sub_dir in (path for path in contents if path.is_dir()):
        write_package_build_file(sub_dir)


def write_demo_build_file(path):
    contents = filter_contents(path)
    if not contents:  # No point having meson.build files in empty directories.
        return
    demo_files = ', '.join(f"'{path.name}'" for path in contents if path.is_file())
    sub_dirs = '\n'.join(f"subdir('{path.name}')" for path in contents if path.is_dir())
    build = path / "meson.build"
    text = DEMOS_TEMPLATE.format(demo_files=demo_files, sub_dirs=sub_dirs)
    # Remove the double newline if sub_dirs is an empty list.
    text = text.removesuffix('\n\n')
    build.write_text(text)
    for sub_dir in (path for path in contents if path.is_dir()):
        write_demo_build_file(sub_dir)


def write_namespace_build_file(path):
    package_subdirs = sorted(
        path for path in path.iterdir()
        if path.is_dir() and not path.name in EXCLUDE_DIRS
    )
    file_contents = "\n".join(f"subdir('{subdir.name}')" for subdir in package_subdirs)
    build = PACKAGE_DIR / "meson.build"
    build.write_text(file_contents)


if __name__ == "__main__":
    # First, generate all the meson.build files for the package directory.
    # Namespace-only directory will just be a list of subdir commands.
    write_namespace_build_file(PACKAGE_DIR)
    # All other package-directories containing modules will have at least __init__.py
    # so are not subdirectory-only containers. They need the full meson.build.
    package_subdirs = (path for path in PACKAGE_DIR.iterdir() if path.is_dir())
    for sub_dir in package_subdirs:
        write_package_build_file(sub_dir)
    # Finally, write the meson.build files for the demos directory.
    write_demo_build_file(DEMOS_DIR)
