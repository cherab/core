py_files = files('__init__.py')
pxd_files = files('__init__.pxd', 'elements.pxd', 'gaunt.pxd', 'interface.pxd', 'line.pxd', 'rates.pxd', 'zeeman.pxd')
pyx_files = files('elements.pyx', 'gaunt.pyx', 'interface.pyx', 'line.pyx', 'rates.pyx', 'zeeman.pyx')
data_files = files()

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

subdir('data')
subdir('tests')
