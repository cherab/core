demo_files = files('adf15_plots.py', 'beam_plasma_interaction_rates.py', 'frac_abundance.py', 'plot_thermalxcrates.py')

install_subdir = fs.parent(files('meson.build'))
# Strip leading demos directory.
install_subdir = fs.relative_to(install_subdir, 'demos')
install_data(
    demo_files,
    install_dir: f'{datadir}/share/cherab/demos/core/@install_subdir@',
)
