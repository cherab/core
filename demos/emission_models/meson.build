demo_files = files('beam_emission_spectrum.py', 'bremsstrahlung.py', 'charge_exchange.py', 'multiplet.py', 'stark_broadening.py', 'stark_zeeman.py', 'thermal_charge_exchange.py', 'zeeman_splitting.py')

install_subdir = fs.parent(files('meson.build'))
# Strip leading demos directory.
install_subdir = fs.relative_to(install_subdir, 'demos')
install_data(
    demo_files,
    install_dir: f'{datadir}/share/cherab/demos/core/@install_subdir@',
)
