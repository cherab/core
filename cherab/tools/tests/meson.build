py_files = files('__init__.py', 'test_admt.py', 'test_inversions.py', 'test_ionization_balance.py', 'test_observer_groups.py', 'test_plasma_slabs.py', 'test_raytransfer.py', 'test_sart_opencl.py', 'test_spectroscopic_instruments.py', 'test_voxels.py')
pxd_files = files()
pyx_files = files()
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
