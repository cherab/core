demo_files = files('#meson.build#', 'balmer_series.py', 'beam.py', 'plasma-and-beam.py')

install_subdir = fs.parent(files('meson.build'))
# Strip leading demos directory.
install_subdir = fs.relative_to(install_subdir, 'demos')
install_data(
    demo_files,
    install_dir: f'{datadir}/share/cherab/demos/core/@install_subdir@',
)

subdir('emission_models')
subdir('equilibrium')
subdir('generomak')
subdir('laser')
subdir('observers')
subdir('openadas')
subdir('particle_distribution')
subdir('plasmas')
subdir('radiation_loads')
subdir('ray_transfer')
