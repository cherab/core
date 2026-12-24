py_files = files('__init__.py')
pxd_files = files('__init__.pxd', 'clamp.pxd', 'mappers.pxd', 'mask.pxd', 'samplers.pxd', 'slice.pxd')
pyx_files = files('clamp.pyx', 'mappers.pyx', 'mask.pyx', 'samplers.pyx', 'slice.pyx')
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

subdir('caching')
subdir('function')
subdir('integrators')
subdir('interpolators')
subdir('tests')
subdir('transform')
