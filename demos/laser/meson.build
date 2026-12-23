demo_files = files('laser_profile.py', 'laser_spectrum.py', 'model_seldenmatoba.py', 'thomson_scattering.py')

install_subdir = fs.parent(files('meson.build'))
# Strip leading demos directory.
install_subdir = fs.relative_to(install_subdir, 'demos')
install_data(
    demo_files,
    install_dir: f'{datadir}/share/cherab/demos/core/@install_subdir@',
)
