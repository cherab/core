py_files = files('__init__.py', 'test_beam.py', 'test_beamcxline.py', 'test_bremsstrahlung.py', 'test_distribution.py', 'test_line_emission.py', 'test_lineshapes.py', 'test_species.py', 'test_total_radiated_power.py')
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
