py_files = files('__init__.py')
pxd_files = files('__init__.pxd', 'bremsstrahlung.pxd', 'impact_excitation.pxd', 'recombination.pxd', 'thermal_cx.pxd', 'total_radiated_power.pxd')
pyx_files = files('bremsstrahlung.pyx', 'impact_excitation.pyx', 'recombination.pyx', 'thermal_cx.pyx', 'total_radiated_power.pyx')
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

subdir('tests')
