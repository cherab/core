py_files = files('__init__.py', 'annulus_mesh.py')
pxd_files = files('axisymmetric_mesh.pxd', 'toroidal_mesh.pxd')
pyx_files = files('axisymmetric_mesh.pyx', 'toroidal_mesh.pyx')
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
