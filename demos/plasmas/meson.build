demo_files = files('analytic_plasma.py', 'analytic_plasma_function_framework.py', 'beam_into_slab.py', 'ionisation_balance_1d.py', 'ionisation_balance_2d.py', 'mesh_plasma.py', 'slab_plasma.py')

install_subdir = fs.parent(files('meson.build'))
# Strip leading demos directory.
install_subdir = fs.relative_to(install_subdir, 'demos')
install_data(
    demo_files,
    install_dir: f'{datadir}/share/cherab/demos/core/@install_subdir@',
)
